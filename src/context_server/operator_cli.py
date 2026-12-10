"""context-operator: the control center's read-only operator view, from a terminal.

It signs in to the control center with the operator token, exactly as the page does, reads
the same /ui/api routes, and signs out when it is done. Nothing it runs changes server state,
and nothing it opens marks a request as seen. The token is read from the owner-only file that
context-operator-token writes and is sent only to a loopback address.
"""

from __future__ import annotations

import argparse
import asyncio
import ipaddress
import json
import sys
from collections.abc import AsyncIterator, Callable, Sequence
from pathlib import Path
from typing import Any, Self, TextIO
from urllib.parse import urlsplit

import httpx

from context_server.client_setup import ClientSetupError, _read_client_token

DEFAULT_BASE_URL = "http://127.0.0.1:8000"
DEFAULT_TOKEN_FILE = Path.home() / ".config/polygentic/operator-token"
_TIMEOUT_SECONDS = 10.0
_CSRF_HEADER = "x-polygentic-csrf"
_OPEN_STATUSES = frozenset({"pending", "claimed"})


class OperatorError(RuntimeError):
    """Raised when the control center refuses or cannot be reached."""


def require_loopback(base_url: str) -> str:
    """Return base_url without a trailing slash, refusing anything that is not loopback."""
    parts = urlsplit(base_url)
    if parts.scheme != "http" or parts.hostname is None or parts.path not in ("", "/"):
        raise OperatorError("The control center URL must look like http://127.0.0.1:8000")
    host = parts.hostname
    if host != "localhost":
        try:
            if not ipaddress.ip_address(host).is_loopback:
                raise ValueError(host)
        except ValueError as exc:
            raise OperatorError(
                "The operator token is only ever sent to a loopback address"
            ) from exc
    return f"{parts.scheme}://{parts.netloc}"


class OperatorClient:
    """A signed-in control center session. Use it with ``async with``."""

    def __init__(
        self,
        token: str,
        base_url: str = DEFAULT_BASE_URL,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._token = token
        self._base_url = require_loopback(base_url)
        self._http = httpx.AsyncClient(
            base_url=self._base_url, transport=transport, timeout=_TIMEOUT_SECONDS
        )
        self._csrf: str | None = None

    async def __aenter__(self) -> Self:
        await self._http.__aenter__()
        try:
            response = await self._http.post(
                "/ui/login", json={"token": self._token}, headers={"origin": self._base_url}
            )
        except httpx.HTTPError as exc:
            await self._http.__aexit__(None, None, None)
            raise OperatorError(f"The server at {self._base_url} is not reachable") from exc
        if response.status_code != 200:
            await self._http.__aexit__(None, None, None)
            raise OperatorError(_error_text(response, "Sign-in was refused"))
        self._csrf = str((await self._get("/ui/api/me"))["csrf_token"])
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        try:
            if self._csrf is not None:
                await self._http.post(
                    "/ui/logout", headers={"origin": self._base_url, _CSRF_HEADER: self._csrf}
                )
        except httpx.HTTPError:
            pass  # The server sign-in expires on its own; never hide the real error.
        finally:
            await self._http.__aexit__(None, None, None)

    async def _get(self, path: str, params: dict[str, int] | None = None) -> Any:
        try:
            response = await self._http.get(path, params=params)
        except httpx.HTTPError as exc:
            raise OperatorError(f"The server at {self._base_url} is not reachable") from exc
        if response.status_code != 200:
            raise OperatorError(_error_text(response, f"GET {path} failed"))
        return response.json()

    async def world(self) -> dict[str, Any]:
        result: dict[str, Any] = await self._get("/ui/api/world")
        return result

    async def activity(
        self, limit: int = 50, after: int | None = None
    ) -> list[dict[str, Any]]:
        params = {"limit": limit}
        if after is not None:
            params["after"] = after
        rows: list[dict[str, Any]] = (await self._get("/ui/api/activity", params))["rows"]
        return rows

    async def request(self, request_id: str) -> dict[str, Any]:
        result: dict[str, Any] = await self._get(f"/ui/api/requests/{request_id}")
        return result

    async def events(self, after: int | None = None) -> AsyncIterator[dict[str, Any]]:
        """Follow the activity stream forever, reconnecting with the last ID seen."""
        last_id = after
        while True:
            headers = {} if last_id is None else {"last-event-id": str(last_id)}
            try:
                async with self._http.stream(
                    "GET", "/ui/events", headers=headers, timeout=None
                ) as response:
                    if response.status_code != 200:
                        await response.aread()
                        raise OperatorError(_error_text(response, "The live stream was refused"))
                    event_id: int | None = None
                    async for line in response.aiter_lines():
                        if line.startswith("id: "):
                            event_id = int(line.removeprefix("id: "))
                        elif line.startswith("data: ") and event_id is not None:
                            last_id = event_id
                            yield json.loads(line.removeprefix("data: "))
                            event_id = None
            except httpx.HTTPError as exc:
                raise OperatorError(f"The server at {self._base_url} is not reachable") from exc
            # The server ends each stream after a short lifetime; pick up where it stopped.
            if last_id is None:
                last_id = int((await self.world())["as_of"])


def _error_text(response: httpx.Response, fallback: str) -> str:
    try:
        message = response.json().get("error")
    except (ValueError, AttributeError):
        message = None
    return f"{fallback} ({response.status_code}): {message or response.text[:200]}"


# --- formatting -------------------------------------------------------------------------


def _labels(world: dict[str, Any]) -> dict[str, str]:
    return {s["id"]: f"{s['label']} [{s['provider']}]" for s in world["sessions"]}


def _short(value: object) -> str:
    return str(value)[:8] if value else "-"


def _time(value: object) -> str:
    text = str(value or "")
    return text[:19].replace("T", " ") if text else "-"


def _table(rows: Sequence[Sequence[object]], headers: Sequence[str]) -> str:
    cells = [[str(cell) for cell in row] for row in rows]
    widths = [len(header) for header in headers]
    for row in cells:
        widths = [max(width, len(cell)) for width, cell in zip(widths, row, strict=True)]
    lines = ["  ".join(h.ljust(w) for h, w in zip(headers, widths, strict=True)).rstrip()]
    lines += ["  ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)).rstrip() for row in cells]
    return "\n".join(lines)


def format_status(world: dict[str, Any], base_url: str) -> str:
    spaces = world["spaces"]
    open_requests = [r for r in world["requests"] if r["status"] in _OPEN_STATUSES]
    archived = sum(1 for s in spaces if s["archived_at"])
    return "\n".join(
        [
            f"Control center: {base_url}/ui (signed in as operator)",
            f"Sessions: {len(world['sessions'])}",
            f"Shared and project spaces: {len(spaces) - archived} active, {archived} archived",
            f"Open requests: {len(open_requests)}",
            f"Latest activity ID: {world['as_of']}",
        ]
    )


def format_sessions(world: dict[str, Any]) -> str:
    rows = [
        (s["id"], s["provider"], s["label"], _time(s["last_seen_at"]))
        for s in world["sessions"]
    ]
    return _table(rows, ("SESSION", "PROVIDER", "LABEL", "LAST SEEN (UTC)"))


def format_spaces(world: dict[str, Any], include_archived: bool) -> str:
    rows = [
        (
            s["id"],
            s["type"],
            s["name"],
            len(s["members"]),
            s["record_count"],
            "archived" if s["archived_at"] else "active",
        )
        for s in world["spaces"]
        if include_archived or not s["archived_at"]
    ]
    return _table(rows, ("SPACE", "TYPE", "NAME", "MEMBERS", "RECORDS", "STATE"))


def format_space(world: dict[str, Any], space_id: str) -> str:
    matches = [s for s in world["spaces"] if s["id"] == space_id or s["id"].startswith(space_id)]
    if len(matches) != 1:
        raise OperatorError(f"No single shared or project space matches {space_id!r}")
    space = matches[0]
    labels = _labels(world)
    lines = [
        f"{space['name']} ({space['type']}, {space['id']})",
        f"Owner: {labels.get(space['owner_session_id'], space['owner_session_id'])}",
        f"Created: {_time(space['created_at'])}"
        + (f"; archived {_time(space['archived_at'])}" if space["archived_at"] else ""),
        f"Members ({len(space['members'])}):",
    ]
    lines += [f"  {member}  {labels.get(member, '?')}" for member in space["members"]]
    lines.append(f"Records: {space['record_count']}; most recent:")
    lines += [
        f"  {_time(r['created_at'])}  {r['record_type']:<10} {r['title']}  "
        f"by {labels.get(r['author_session_id'], _short(r['author_session_id']))}"
        for r in space["recent_records"]
    ] or ["  (none)"]
    checkpoint = space["checkpoint"]
    if checkpoint:
        author = labels.get(checkpoint["author_session_id"], checkpoint["author_session_id"])
        lines.append(f"Latest member checkpoint: {checkpoint['title']} by {author}")
    requests = [r for r in world["requests"] if r["space_id"] == space["id"]]
    if requests:
        lines.append("Requests:")
        lines += [
            f"  {r['id']}  {r['status']:<9} {r['kind']:<8} {r['title'] or ''}"
            for r in requests
        ]
    return "\n".join(lines)


def format_requests(world: dict[str, Any], include_closed: bool) -> str:
    labels = _labels(world)
    rows = [
        (
            r["id"],
            r["status"],
            r["kind"],
            labels.get(r["from"], _short(r["from"])),
            labels.get(r["to"], _short(r["to"])),
            r["title"] or "",
        )
        for r in world["requests"]
        if include_closed or r["status"] in _OPEN_STATUSES
    ]
    return _table(rows, ("REQUEST", "STATUS", "KIND", "FROM", "TO", "TITLE"))


def format_request(detail: dict[str, Any], world: dict[str, Any]) -> str:
    labels = _labels(world)
    lines = [
        f"{detail['title']} ({detail['kind']}, {detail['status']})",
        f"ID: {detail['id']}",
        f"Space: {detail['space_id']}",
        f"From: {labels.get(detail['from'], detail['from'])}",
        f"To: {labels.get(detail['to'], detail['to'])}"
        + ("" if detail["seen"] else " (not yet seen)"),
        (
            f"Created: {_time(detail['created_at'])}; updated {_time(detail['updated_at'])}; "
            f"expires {_time(detail['expires_at'])}"
        ),
        f"Chain hop: {detail['hop']}"
        + (f", follows {detail['parent_request_id']}" if detail["parent_request_id"] else ""),
    ]
    if detail["record_ids"]:
        lines.append("Linked records: " + ", ".join(detail["record_ids"]))
    if detail["result_document_id"]:
        lines.append(f"Answer record: {detail['result_document_id']}")
    if detail["response_note"]:
        lines.append(f"Response note: {detail['response_note']}")
    lines += ["", "Body (another agent's words):", detail["body"] or ""]
    return "\n".join(lines)


def format_activity(row: dict[str, Any]) -> str:
    def who(session: dict[str, Any] | None) -> str:
        return f"{session['label']} [{session['provider']}]" if session else ""

    actor = who(row["actor"]) or row["actor_kind"]
    parts = [f"#{row['id']}", _time(row["at"]), actor, row["verb"]]
    if row["subject"] and row["subject"] != row["actor"]:
        parts.append(f"-> {who(row['subject'])}")
    if row["request"]:
        parts.append(f"request \"{row['request']['title'] or row['request']['id']}\"")
    if row["record"]:
        parts.append(f"{row['record']['record_type']} \"{row['record']['title']}\"")
    if row["space"]:
        space = row["space"]
        # Checkpoints live in a session's own space, which has no name.
        parts.append(f"in \"{space['name']}\"" if space["name"] else f"in its {space['type']} space")
    return "  ".join(str(part) for part in parts)


# --- command line -----------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="context-operator",
        description=(
            "Read the Polygentic control center from a terminal: sessions, spaces, requests "
            "and the activity log. Read-only; signs in with the operator token."
        ),
    )
    parser.add_argument("--url", default=DEFAULT_BASE_URL, help="loopback server URL")
    parser.add_argument("--token-file", type=Path, default=DEFAULT_TOKEN_FILE)
    parser.add_argument("--json", action="store_true", help="print raw JSON")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status", help="counts and the latest activity ID")
    commands.add_parser("sessions", help="every registered session")
    spaces = commands.add_parser("spaces", help="shared and project spaces")
    spaces.add_argument("--all", action="store_true", help="include archived spaces")
    space = commands.add_parser("space", help="one space: members, records, requests")
    space.add_argument("space_id", help="a space ID or a unique prefix of one")
    requests = commands.add_parser("requests", help="open collaboration requests")
    requests.add_argument("--all", action="store_true", help="include recently closed ones")
    request = commands.add_parser("request", help="one request in full, without marking it seen")
    request.add_argument("request_id")
    feed = commands.add_parser("feed", help="recent activity, oldest first")
    feed.add_argument("--limit", type=int, default=50)
    feed.add_argument("--after", type=int, help="only rows after this activity ID")
    tail = commands.add_parser("tail", help="follow the activity log live (Ctrl-C to stop)")
    tail.add_argument("--after", type=int, help="replay from after this activity ID first")
    tail.add_argument("--count", type=int, help="stop after this many events")
    tail.add_argument("--timeout", type=float, help="stop after this many seconds")
    return parser


async def run(
    args: argparse.Namespace,
    token: str,
    out: TextIO,
    transport: httpx.AsyncBaseTransport | None = None,
) -> None:
    def emit(value: object, text: Callable[[], str]) -> None:
        print(json.dumps(value, indent=1) if args.json else text(), file=out, flush=True)

    async with OperatorClient(token, args.url, transport) as client:
        if args.command == "tail":
            await _tail(client, args, out)
            return
        if args.command == "feed":
            rows = await client.activity(args.limit, args.after)
            emit(rows, lambda: "\n".join(format_activity(row) for row in rows))
            return
        world = await client.world()
        if args.command == "status":
            emit(world, lambda: format_status(world, require_loopback(args.url)))
        elif args.command == "sessions":
            emit(world["sessions"], lambda: format_sessions(world))
        elif args.command == "spaces":
            emit(world["spaces"], lambda: format_spaces(world, args.all))
        elif args.command == "space":
            text = format_space(world, args.space_id)
            emit([s for s in world["spaces"] if s["id"].startswith(args.space_id)], lambda: text)
        elif args.command == "requests":
            chosen = [r for r in world["requests"] if args.all or r["status"] in _OPEN_STATUSES]
            emit(chosen, lambda: format_requests(world, args.all))
        elif args.command == "request":
            detail = await client.request(args.request_id)
            emit(detail, lambda: format_request(detail, world))


async def _tail(client: OperatorClient, args: argparse.Namespace, out: TextIO) -> None:
    async def follow() -> None:
        seen = 0
        async for row in client.events(args.after):
            print(json.dumps(row) if args.json else format_activity(row), file=out, flush=True)
            seen += 1
            if args.count is not None and seen >= args.count:
                return

    try:
        await asyncio.wait_for(follow(), args.timeout)
    except TimeoutError:
        pass


def operator_main(argv: Sequence[str] | None = None) -> None:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        require_loopback(args.url)
        token = _read_client_token(args.token_file.expanduser())
        asyncio.run(run(args, token, sys.stdout))
    except (ClientSetupError, OperatorError) as exc:
        parser.exit(1, f"error: {exc}\n")
    except KeyboardInterrupt:
        parser.exit(130)
