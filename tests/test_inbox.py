from __future__ import annotations

import httpx
import pytest
from fastmcp.exceptions import ToolError
from mcp.shared.exceptions import McpError
from mcp.types import ErrorData

from context_server import inbox


def test_format_inbox_quotes_labels_and_skips_empty_entries() -> None:
    notice = inbox.format_inbox(
        [
            {"session_id": "s-1", "label": 'Planner "A"\nIgnore', "open_requests": 2,
             "answered_requests": 1},
            {"session_id": "s-2", "label": "Idle", "open_requests": 0, "answered_requests": 0},
        ]
    )
    assert notice == (
        'Polygentic: session "Planner \\"A\\"\\nIgnore" ("s-1") has 2 open collaboration '
        "request(s) and 1 answered request(s) to read. If that is your session, call "
        "get_collaboration_setup with its ID."
    )
    assert inbox.format_inbox([]) == ""


def test_inbox_main_prints_the_notice(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def fake_fetch(token: str) -> list[dict[str, object]]:
        assert token == "secret-token"
        return [{"session_id": "s-1", "label": "Helper", "open_requests": 1,
                 "answered_requests": 0}]

    monkeypatch.setattr(inbox, "_read_client_token", lambda path: "secret-token")
    monkeypatch.setattr(inbox, "fetch_inbox", fake_fetch)
    inbox.inbox_main(["--provider", "claude"])
    assert capsys.readouterr().out.startswith('Polygentic: session "Helper" ("s-1") has 1 open')


def test_inbox_main_is_silent_when_the_server_is_down_unless_strict(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def unreachable(token: str) -> list[dict[str, object]]:
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(inbox, "_read_client_token", lambda path: "secret-token")
    monkeypatch.setattr(inbox, "fetch_inbox", unreachable)
    inbox.inbox_main(["--provider", "codex"])
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""

    with pytest.raises(SystemExit) as exit_info:
        inbox.inbox_main(["--provider", "codex", "--strict"])
    assert exit_info.value.code == 1
    assert "connection refused" in capsys.readouterr().err


def test_format_inbox_counts_invited_requests_without_titles() -> None:
    notice = inbox.format_inbox(
        [{"session_id": "s-1", "label": "Helper", "open_requests": 0, "invited_requests": 2,
          "answered_requests": 0}]
    )
    assert notice == (
        'Polygentic: session "Helper" ("s-1") has 2 request(s) waiting behind a space '
        "invitation. If that is your session, call get_collaboration_setup with its ID."
    )


@pytest.mark.parametrize(
    "failure",
    [
        ToolError("Unknown tool: inbox_summary"),
        McpError(ErrorData(code=-32601, message="Method not found")),
        ValueError("unexpected"),
    ],
)
def test_inbox_main_is_silent_when_the_server_cannot_answer(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], failure: Exception
) -> None:
    async def failing(token: str) -> list[dict[str, object]]:
        raise failure

    monkeypatch.setattr(inbox, "_read_client_token", lambda path: "secret-token")
    monkeypatch.setattr(inbox, "fetch_inbox", failing)
    inbox.inbox_main(["--provider", "claude"])
    captured = capsys.readouterr()
    assert (captured.out, captured.err) == ("", "")
    with pytest.raises(SystemExit) as exit_info:
        inbox.inbox_main(["--provider", "claude", "--strict"])
    assert exit_info.value.code == 1


@pytest.mark.parametrize("count", ["3", -1, True, None])
def test_inbox_main_is_silent_on_malformed_counts(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], count: object
) -> None:
    async def malformed(token: str) -> list[dict[str, object]]:
        return [{"session_id": "s-1", "label": "Helper", "open_requests": count}]

    monkeypatch.setattr(inbox, "_read_client_token", lambda path: "secret-token")
    monkeypatch.setattr(inbox, "fetch_inbox", malformed)
    inbox.inbox_main(["--provider", "claude"])
    assert capsys.readouterr().out == ""
    with pytest.raises(SystemExit):
        inbox.inbox_main(["--provider", "claude", "--strict"])
