from __future__ import annotations

import hashlib
import io
import json
import os
from collections.abc import Sequence
from pathlib import Path

import httpx
import pytest
from starlette.applications import Starlette

from context_server import control_center
from context_server.config import ProviderCredential, Settings
from context_server.memory import MemoryService
from context_server.operator_cli import (
    OperatorClient,
    OperatorError,
    _parser,
    operator_main,
    require_loopback,
    run,
)
from context_server.server import create_app
from context_server.storage import MemoryDatabase

OPERATOR_TOKEN = "operator-test-token"
AGENT_TOKEN = "codex-test-token"
BASE = "http://127.0.0.1:8000"


class FakeEmbedder:
    async def embed(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        return [tuple([1.0] + [0.0] * 383) for _ in texts]


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _app(database: MemoryDatabase) -> Starlette:
    settings = Settings(
        credentials=(ProviderCredential("codex", _digest(AGENT_TOKEN)),),
        operator_token_sha256=_digest(OPERATOR_TOKEN),
    )
    return create_app(settings, memory_database=database, embedder=FakeEmbedder())


async def _populate(memory: MemoryService) -> dict[str, str]:
    owner = await memory.register_session("codex", "Owner", "owner-register")
    member = await memory.register_session("claude", "Member", "member-register")
    space = await memory.create_space("codex", owner.session_id, "shared", "Pairing", "create")
    invitation = await memory.invite_session(
        "codex", owner.session_id, space.space_id, member.session_id
    )
    await memory.accept_invitation("claude", member.session_id, invitation.invitation_id)
    await memory.put_context(
        provider="codex",
        session_id=owner.session_id,
        title="Retry policy notes",
        content="Three retries with jitter.",
        record_type="finding",
        idempotency_key="notes",
        space_id=space.space_id,
    )
    request = await memory.request_collaboration(
        provider="codex",
        session_id=owner.session_id,
        space_id=space.space_id,
        target_session_id=member.session_id,
        kind="review",
        title="Review the retry policy",
        body="Please check whether three retries is enough.",
        idempotency_key="ask",
    )
    return {
        "owner": owner.session_id,
        "member": member.session_id,
        "space": space.space_id,
        "request": request.request_id,
    }


async def _cli(app: Starlette, *argv: str, token: str = OPERATOR_TOKEN) -> str:
    out = io.StringIO()
    await run(_parser().parse_args(list(argv)), token, out, httpx.ASGITransport(app=app))
    return out.getvalue()


@pytest.fixture
async def served() -> tuple[Starlette, MemoryDatabase, dict[str, str]]:
    database = MemoryDatabase()
    ids = await _populate(MemoryService(database, FakeEmbedder()))
    return _app(database), database, ids


async def test_read_commands_show_the_operator_view(
    served: tuple[Starlette, MemoryDatabase, dict[str, str]],
) -> None:
    app, database, ids = served
    async with app.router.lifespan_context(app):
        status = await _cli(app, "status")
        assert "Sessions: 2" in status
        assert "1 active, 0 archived" in status
        assert "Open requests: 1" in status
        assert f"Latest activity ID: {database.latest_activity_id()}" in status

        sessions = await _cli(app, "sessions")
        assert ids["owner"] in sessions and "Member" in sessions and "claude" in sessions

        spaces = await _cli(app, "spaces")
        assert ids["space"] in spaces and "Pairing" in spaces

        space = await _cli(app, "space", ids["space"][:8])
        assert "Retry policy notes" in space
        assert "Member [claude]" in space and "Review the retry policy" in space

        requests = await _cli(app, "requests")
        assert ids["request"] in requests and "Owner [codex]" in requests

        detail = await _cli(app, "request", ids["request"])
        assert "Please check whether three retries is enough." in detail
        assert "(not yet seen)" in detail

        feed = await _cli(app, "feed", "--limit", "100")
        assert "request_created" in feed or "Review the retry policy" in feed
        assert feed.count("\n") == database.latest_activity_id()

        raw = json.loads(await _cli(app, "--json", "sessions"))
        assert {session["id"] for session in raw} == {ids["owner"], ids["member"]}


async def test_reading_a_request_does_not_mark_it_seen_or_change_state(
    served: tuple[Starlette, MemoryDatabase, dict[str, str]],
) -> None:
    app, database, ids = served
    async with app.router.lifespan_context(app):
        before = database.latest_activity_id()
        await _cli(app, "request", ids["request"])
        await _cli(app, "requests", "--all")
        assert database.latest_activity_id() == before
        detail = json.loads(await _cli(app, "--json", "request", ids["request"]))
        assert detail["seen"] is False and detail["status"] == "pending"


async def test_each_run_signs_out_afterwards(
    served: tuple[Starlette, MemoryDatabase, dict[str, str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app, _database, _ids = served
    sessions = control_center.OperatorSessions()
    created: list[str] = []
    original = sessions.create

    def track() -> tuple[str, str]:
        cookie, csrf = original()
        created.append(cookie)
        return cookie, csrf

    monkeypatch.setattr(sessions, "create", track)
    monkeypatch.setattr(control_center, "OperatorSessions", lambda: sessions)
    app = _app(_database)
    async with app.router.lifespan_context(app):
        await _cli(app, "status")
        await _cli(app, "sessions")
    assert len(created) == 2
    assert all(sessions.lookup(cookie) is None for cookie in created)


async def test_an_agent_token_is_refused(
    served: tuple[Starlette, MemoryDatabase, dict[str, str]],
) -> None:
    app, _database, _ids = served
    async with app.router.lifespan_context(app):
        with pytest.raises(OperatorError, match="401"):
            await _cli(app, "status", token=AGENT_TOKEN)


async def test_tail_replays_then_stops_at_the_count(
    served: tuple[Starlette, MemoryDatabase, dict[str, str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(control_center, "STREAM_LIFETIME_SECONDS", 0.2)
    monkeypatch.setattr(control_center, "STREAM_POLL_SECONDS", 0.05)
    app, database, _ids = served
    async with app.router.lifespan_context(app):
        lines = (await _cli(app, "--json", "tail", "--after", "2", "--count", "3")).splitlines()
        assert [json.loads(line)["id"] for line in lines] == [3, 4, 5]
        # With nothing new, --timeout ends a follow that would otherwise wait forever.
        latest = str(database.latest_activity_id())
        assert await _cli(app, "tail", "--after", latest, "--timeout", "0.5") == ""


def test_the_token_is_only_sent_to_loopback() -> None:
    assert require_loopback("http://127.0.0.1:8000/") == "http://127.0.0.1:8000"
    assert require_loopback("http://localhost:9000") == "http://localhost:9000"
    assert require_loopback("http://[::1]:8000") == "http://[::1]:8000"
    for url in ("http://example.com:8000", "https://127.0.0.1:8000", "http://10.0.0.5:8000",
                "http://127.0.0.1:8000/ui", "127.0.0.1:8000"):
        with pytest.raises(OperatorError):
            require_loopback(url)
    with pytest.raises(OperatorError):
        OperatorClient(OPERATOR_TOKEN, "http://example.com:8000")


@pytest.mark.skipif(os.name == "nt", reason="owner-only file modes are POSIX")
def test_cli_reports_an_unreachable_server_and_a_missing_token(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    token_file = tmp_path / "operator-token"
    with pytest.raises(SystemExit) as missing:
        operator_main(["--token-file", str(token_file), "status"])
    assert missing.value.code == 1
    token_file.write_text(OPERATOR_TOKEN)
    token_file.chmod(0o600)
    tmp_path.chmod(0o700)
    with pytest.raises(SystemExit) as unreachable:
        # Port 9 (discard) on loopback refuses connections on every test host.
        operator_main(["--url", "http://127.0.0.1:9", "--token-file", str(token_file), "status"])
    assert unreachable.value.code == 1
    assert "not reachable" in capsys.readouterr().err
