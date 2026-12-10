"""Print a one-line notice of waiting collaboration requests, for client prompt hooks.

A hook such as Claude Code's ``UserPromptSubmit`` runs ``context-inbox --provider claude``
before each prompt. When any of that provider's sessions has an open request, or an answer to
a request it sent, the command prints a short notice that the client adds to the agent's
context. Requests that wait behind an invitation are only counted: their titles never reach
the agent before it joins the space. It prints nothing when there is nothing to report, and by
default it also prints nothing and exits 0 on any failure (a stopped server, an older server
without inbox_summary, a malformed reply), so the hook never blocks a person's prompt.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import Sequence
from pathlib import Path

from fastmcp import Client

from context_server.client_setup import _ENDPOINT, _read_client_token

_TIMEOUT_SECONDS = 3.0


class InboxError(RuntimeError):
    """Raised when the inbox could not be read."""


async def fetch_inbox(token: str, endpoint: str = _ENDPOINT) -> list[dict[str, object]]:
    async with Client(
        endpoint, auth=token, timeout=_TIMEOUT_SECONDS, init_timeout=_TIMEOUT_SECONDS
    ) as client:
        result = await client.call_tool("inbox_summary", {})
    content = result.structured_content
    entries = content.get("result") if isinstance(content, dict) else None
    if not isinstance(entries, list) or not all(isinstance(item, dict) for item in entries):
        raise InboxError("The MCP server returned an invalid inbox summary")
    return entries


def _count(entry: dict[str, object], key: str) -> int:
    value = entry.get(key, 0)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise InboxError(f"The MCP server returned an invalid {key} count")
    return value


def format_inbox(entries: Sequence[dict[str, object]]) -> str:
    lines: list[str] = []
    for entry in entries:
        open_requests = _count(entry, "open_requests")
        invited = _count(entry, "invited_requests")
        answered = _count(entry, "answered_requests")
        if not open_requests and not invited and not answered:
            continue
        parts = []
        if open_requests:
            parts.append(f"{open_requests} open collaboration request(s)")
        if invited:
            parts.append(f"{invited} request(s) waiting behind a space invitation")
        if answered:
            parts.append(f"{answered} answered request(s) to read")
        # json.dumps quotes the agent-chosen label and escapes any control characters.
        label = json.dumps(str(entry.get("label", "")))
        session_id = json.dumps(str(entry.get("session_id", "")))
        lines.append(
            f"Polygentic: session {label} ({session_id}) has {' and '.join(parts)}. "
            "If that is your session, call get_collaboration_setup with its ID."
        )
    return "\n".join(lines)


def inbox_main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Print a notice of waiting Polygentic collaboration requests for one provider's "
            "sessions; intended for client prompt hooks."
        )
    )
    parser.add_argument("--provider", choices=("codex", "claude", "copilot"), required=True)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Report errors and exit 1 instead of printing nothing.",
    )
    args = parser.parse_args(argv)
    token_path = Path.home() / ".config/polygentic" / f"client-token-{args.provider}"
    try:
        token = _read_client_token(token_path)
        notice = format_inbox(asyncio.run(fetch_inbox(token)))
    # A prompt hook must never block the person's prompt, whatever went wrong.
    except Exception as exc:  # noqa: BLE001
        if args.strict:
            parser.exit(1, f"error: {exc}\n")
        return
    if notice:
        print(notice)
