"""Machines other than the hub: their credentials, enrollment, and the remote listener.

The hub (the machine the server runs on) authenticates its agents with the credential file,
as it always has. Every other machine reaches the server through a second loopback port that
only a private-network proxy such as Tailscale Serve forwards to. Calls are told apart by the
port they arrived on, never by a header, and that port accepts only machine credentials:
tokens issued per machine and provider, kept as digests in the database so the operator can
revoke them while the server runs.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import math
import sqlite3
import time
from collections import deque
from collections.abc import Sequence
from contextvars import ContextVar
from datetime import timedelta
from pathlib import Path
from typing import Literal

from fastmcp.server.auth import AccessToken
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from context_server.backup import _data_dir
from context_server.storage import (
    LOCAL_MACHINE,
    MemoryAccessError,
    MemoryConflictError,
    MemoryDatabase,
    MemoryNotFoundError,
    MemoryStorageError,
)

Listener = Literal["local", "remote"]
LOCAL_LISTENER: Listener = "local"
REMOTE_LISTENER: Listener = "remote"
# Set by RequestBoundaryMiddleware from the port each request arrived on.
LISTENER: ContextVar[Listener] = ContextVar("polygentic_listener", default=LOCAL_LISTENER)

ENROLL_PATH = "/enroll"
MAX_TOKEN_CHARACTERS = 4096
# A credential's last-used time is written at most this often, so a busy machine does not
# turn every call into a database write.
LAST_USED_RESOLUTION_SECONDS = 60.0
MAX_ENROLLMENT_BODY_BYTES = 1024
# Every failed redemption counts against one shared budget. Past it, enrollment is closed
# for the rest of the window, so codes cannot be guessed at the remote rate limit.
MAX_ENROLLMENT_FAILURES = 10
ENROLLMENT_FAILURE_WINDOW_SECONDS = 600.0
DEFAULT_ENROLLMENT_MINUTES = 15


class MachineTokenVerifier:
    """Verify tokens issued to remote machines against the database on every call.

    A revoked machine or credential stops working on its next call; nothing is cached.
    """

    def __init__(self, database: MemoryDatabase) -> None:
        self._database = database
        self._last_touched: dict[str, float] = {}

    async def verify_token(self, token: str) -> AccessToken | None:
        if not token or len(token) > MAX_TOKEN_CHARACTERS:
            return None
        try:
            # Off the event loop: the lookup takes the database lock, which a slow write in
            # a worker thread can hold for seconds.
            credential = await asyncio.to_thread(self._database.machine_credential, token)
        except (MemoryStorageError, sqlite3.Error):
            return None
        if credential is None:
            return None
        now = time.monotonic()
        last = self._last_touched.get(credential.credential_id)
        if last is None or now - last >= LAST_USED_RESOLUTION_SECONDS:
            self._last_touched[credential.credential_id] = now
            try:
                await asyncio.to_thread(
                    self._database.touch_machine_credential, credential.credential_id
                )
            except (MemoryStorageError, sqlite3.Error):
                pass
        return AccessToken(
            token=token,
            client_id=f"{credential.provider}@{credential.machine}",
            scopes=["mcp:connect"],
            expires_at=None,
            claims={"provider": credential.provider, "machine": credential.machine},
        )


class EnrollmentEndpoint:
    """POST /enroll on the remote listener: exchange a one-time code for a machine token."""

    def __init__(self, database: MemoryDatabase) -> None:
        self._database = database
        self._failures: deque[float] = deque()

    def _locked_out(self, now: float) -> bool:
        while self._failures and now - self._failures[0] >= ENROLLMENT_FAILURE_WINDOW_SECONDS:
            self._failures.popleft()
        return len(self._failures) >= MAX_ENROLLMENT_FAILURES

    async def handle(self, request: Request) -> Response:
        if LISTENER.get() != REMOTE_LISTENER:
            return _json({"error": "Not found"}, 404)
        if request.method != "POST":
            return _json({"error": "Use POST"}, 405)
        now = time.monotonic()
        if self._locked_out(now):
            retry = math.ceil(ENROLLMENT_FAILURE_WINDOW_SECONDS - (now - self._failures[0]))
            return _json(
                {"error": "Too many failed enrollment attempts; try again later"},
                429,
                {"retry-after": str(max(1, retry))},
            )
        # Counted as a failure until it succeeds, so a burst of concurrent attempts cannot
        # get past the budget while earlier ones are still being checked.
        self._failures.append(now)
        body = await request.body()
        code: object = None
        if len(body) <= MAX_ENROLLMENT_BODY_BYTES:
            try:
                document = json.loads(body)
            except (UnicodeDecodeError, json.JSONDecodeError):
                document = None
            if isinstance(document, dict):
                code = document.get("code")
        issued = None
        if isinstance(code, str):
            try:
                issued = await asyncio.to_thread(self._database.redeem_enrollment, code)
            except MemoryStorageError:
                return _json({"error": "The server could not complete enrollment"}, 503)
        if issued is None:
            return _json({"error": "That enrollment code is not valid"}, 400)
        with contextlib.suppress(ValueError):  # already aged out of the window
            self._failures.remove(now)
        return _json(
            {"token": issued.token, "machine": issued.machine, "provider": issued.provider},
            200,
        )


def _json(
    payload: dict[str, str], status: int, headers: dict[str, str] | None = None
) -> JSONResponse:
    return JSONResponse(
        payload, status_code=status, headers={"cache-control": "no-store", **(headers or {})}
    )


def machine_main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="context-machine",
        description=(
            "Add, rotate, revoke and list the machines whose agents reach this server "
            "through its remote port. Run it on the hub, as the account the server runs as."
        ),
    )
    parser.add_argument("--data-dir", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)

    add = commands.add_parser(
        "add", help="add a machine and print a one-time enrollment code for one provider"
    )
    add.add_argument("machine")
    add.add_argument("--provider", required=True)
    add.add_argument("--minutes", type=int, default=DEFAULT_ENROLLMENT_MINUTES)

    rotate = commands.add_parser(
        "rotate",
        help=(
            "print a new enrollment code for an existing machine; its current token for that "
            "provider keeps working until the new code is used"
        ),
    )
    rotate.add_argument("machine")
    rotate.add_argument("--provider", required=True)
    rotate.add_argument("--minutes", type=int, default=DEFAULT_ENROLLMENT_MINUTES)

    revoke = commands.add_parser(
        "revoke",
        help="revoke every token of a machine at once and cancel its sessions' open requests",
    )
    revoke.add_argument("machine")

    commands.add_parser("list", help="list machines, their providers and sessions")

    args = parser.parse_args(argv)
    data_dir = _data_dir(args.data_dir)
    if not (data_dir / "context.sqlite3").is_file():
        parser.exit(1, f"error: no context database found in {data_dir}\n")
    try:
        database = MemoryDatabase(data_dir)
    except (MemoryStorageError, OSError) as exc:
        parser.exit(1, f"error: {exc}\n")
    try:
        if args.command in ("add", "rotate"):
            enrollment = database.create_enrollment(
                args.machine,
                args.provider,
                timedelta(minutes=args.minutes),
                new_machine=args.command == "add",
            )
            print(f"Enrollment code for {enrollment.provider} on {enrollment.machine}:")
            print(f"  {enrollment.code}")
            print(f"It works once and expires at {enrollment.expires_at} (UTC).")
        elif args.command == "revoke":
            revocation = database.revoke_machine(args.machine)
            print(
                f"Revoked {revocation.machine}: {revocation.revoked_credentials} token(s), "
                f"{revocation.cancelled_requests} open request(s) cancelled."
            )
        else:
            for machine in database.list_machines():
                if machine.machine == LOCAL_MACHINE:
                    state = "this hub (credential file)"
                elif machine.revoked_at is not None:
                    state = f"revoked {machine.revoked_at}"
                else:
                    state = f"added {machine.created_at}"
                providers = ", ".join(
                    f"{p.provider} (last used {p.last_used_at or 'never'})"
                    for p in machine.providers
                )
                print(f"{machine.machine}: {state}")
                print(f"  sessions: {machine.sessions}")
                if machine.machine != LOCAL_MACHINE:
                    print(f"  tokens: {providers or 'none'}")
                    if machine.pending_enrollments:
                        print(f"  unused enrollment codes: {machine.pending_enrollments}")
    except (
        ValueError,
        MemoryAccessError,
        MemoryConflictError,
        MemoryNotFoundError,
        MemoryStorageError,
    ) as exc:
        parser.exit(1, f"error: {exc}\n")
    finally:
        database.close()
