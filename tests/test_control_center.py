from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from collections.abc import AsyncIterator, Callable, Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest
from starlette.applications import Starlette

from context_server import control_center
from context_server.client_setup import ClientSetupError, prepare_operator_token
from context_server.config import (
    ConfigurationError,
    ProviderCredential,
    Settings,
    load_credentials,
    load_operator_digest,
)
from context_server.control_center import (
    COOKIE_NAME,
    SESSION_IDLE_SECONDS,
    OperatorSessions,
    activity_stream,
)
from context_server.memory import MemoryService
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


def _verbs(database: MemoryDatabase) -> list[str]:
    return [str(row["verb"]) for row in database.activity_after(0, 1000)]


@pytest.fixture
async def populated() -> AsyncIterator[tuple[MemoryDatabase, MemoryService, dict[str, str]]]:
    database = MemoryDatabase()
    memory = MemoryService(database, FakeEmbedder())
    try:
        yield database, memory, await _populate(memory)
    finally:
        database.close()


async def test_every_change_lands_in_the_activity_log(
    populated: tuple[MemoryDatabase, MemoryService, dict[str, str]],
) -> None:
    database, memory, ids = populated
    await memory.get_request("claude", ids["member"], ids["request"])
    await memory.claim_request("claude", ids["member"], ids["request"])
    await memory.respond_to_request(
        provider="claude",
        session_id=ids["member"],
        request_id=ids["request"],
        outcome="completed",
        response="Three is enough.",
    )

    assert _verbs(database) == [
        "session_registered",
        "session_registered",
        "space_created",
        "space_invited",
        "space_accepted",
        "record_put",
        "request_created",
        "request_seen",
        "request_claimed",
        "record_put",
        "request_completed",
    ]
    rows = database.activity_after(0, 1000)
    created = rows[6]
    assert created["actor"] == {"id": ids["owner"], "provider": "codex", "label": "Owner"}
    assert created["subject"] == {"id": ids["member"], "provider": "claude", "label": "Member"}
    assert created["space"] == {"id": ids["space"], "name": "Pairing", "type": "shared"}
    request = created["request"]
    assert isinstance(request, dict)
    assert request["title"] == "Review the retry policy"
    assert "body" not in request
    record = rows[5]["record"]
    assert record == {
        "id": record["id"],  # type: ignore[index]
        "title": "Retry policy notes",
        "record_type": "finding",
        "revision": 1,
    }
    ids_in_order = [int(str(row["id"])) for row in rows]
    assert ids_in_order == sorted(ids_in_order)


async def test_a_failed_change_leaves_no_activity_row(
    populated: tuple[MemoryDatabase, MemoryService, dict[str, str]],
) -> None:
    database, memory, ids = populated
    before = database.latest_activity_id()
    with pytest.raises(Exception):  # noqa: B017 - any refusal must roll the log back too
        await memory.claim_request("codex", ids["owner"], ids["request"])
    assert database.latest_activity_id() == before


async def test_reads_are_logged_at_most_once_per_window(
    populated: tuple[MemoryDatabase, MemoryService, dict[str, str]],
) -> None:
    database, memory, ids = populated
    assert database.log_read("claude", ids["member"], "context_searched", ids["space"])
    assert not database.log_read("claude", ids["member"], "context_searched", ids["space"])
    assert database.log_read("claude", ids["member"], "context_assembled")
    with pytest.raises(ValueError):
        database.log_read("claude", ids["member"], "record_put")
    before = database.latest_activity_id()
    await memory.note_read("codex", ids["member"], "context_read")  # wrong provider: no row
    assert database.latest_activity_id() == before


async def test_operator_world_and_request_detail_do_not_change_state(
    populated: tuple[MemoryDatabase, MemoryService, dict[str, str]],
) -> None:
    database, _memory, ids = populated
    world: dict[str, Any] = database.operator_world()
    assert world["as_of"] == database.latest_activity_id()
    [space] = world["spaces"]
    assert space["members"] == [ids["owner"], ids["member"]]
    assert space["record_count"] == 1
    [request] = world["requests"]
    assert request["status"] == "pending"
    assert request["seen"] is False
    detail = database.operator_request(ids["request"])
    assert detail is not None
    assert detail["body"] == "Please check whether three retries is enough."
    assert database.operator_request(ids["request"])["seen"] is False  # type: ignore[index]
    assert database.operator_request("missing") is None


async def test_overdue_requests_read_as_expired_in_the_world(
    populated: tuple[MemoryDatabase, MemoryService, dict[str, str]],
) -> None:
    database, _memory, ids = populated
    database._connection.execute(
        "UPDATE collab_requests SET expires_at = ? WHERE id = ?",
        ("2000-01-01T00:00:00.000000+00:00", ids["request"]),
    )
    overdue: dict[str, Any] = database.operator_world()
    [request] = overdue["requests"]
    assert request["status"] == "expired"


def test_v4_database_backfills_the_activity_log(
    tmp_path: Path, strip_v6_schema: Callable[[sqlite3.Connection], None]
) -> None:
    data_dir = tmp_path / "v4"
    initial = MemoryDatabase(data_dir)
    owner = initial.register_session("codex", "Owner", "owner")
    initial.create_space("codex", owner.session_id, "shared", "Kept", "kept", "kept-hash")
    initial.close()

    connection = sqlite3.connect(data_dir / "context.sqlite3")
    for (trigger,) in connection.execute(
        "SELECT name FROM sqlite_master WHERE type = 'trigger' AND name LIKE 'activity_%'"
    ).fetchall():
        connection.execute(f"DROP TRIGGER {trigger}")
    connection.execute("DROP TABLE activity")
    strip_v6_schema(connection)
    connection.execute("PRAGMA user_version = 4")
    connection.commit()
    connection.close()

    migrated = MemoryDatabase(data_dir)
    try:
        assert migrated._connection.execute("PRAGMA user_version").fetchone()[0] == 6
        assert _verbs(migrated) == ["session_registered", "space_created"]
        other = migrated.register_session("claude", "Later", "later")
        rows = migrated.activity_after(0, 10)
        assert rows[-1]["verb"] == "session_registered"
        assert rows[-1]["actor"]["id"] == other.session_id  # type: ignore[index]
    finally:
        migrated.close()


def test_prune_drops_only_old_rows() -> None:
    database = MemoryDatabase()
    try:
        database.register_session("codex", "Owner", "owner")
        database._connection.execute(
            "INSERT INTO activity(created_at, actor_kind, verb) "
            "VALUES ('2000-01-01T00:00:00.000000+00:00', 'system', 'request_expired')"
        )
        assert database.prune_activity() == 1
        assert _verbs(database) == ["session_registered"]
    finally:
        database.close()


async def test_stream_replays_after_the_given_id_then_follows_new_rows(
    populated: tuple[MemoryDatabase, MemoryService, dict[str, str]],
) -> None:
    database, memory, ids = populated
    start = database.latest_activity_id() - 2
    ticks = iter(range(1000))
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        if len(sleeps) == 1:
            await memory.get_request("claude", ids["member"], ids["request"])

    stream = activity_stream(
        database,
        start,
        still_signed_in=lambda: True,
        lifetime_seconds=50,
        heartbeat_seconds=1000,
        clock=lambda: float(next(ticks)),
        sleep=fake_sleep,
    )
    chunks = [chunk async for chunk in stream]
    events = [chunk for chunk in chunks if chunk.startswith("id: ")]
    verbs = [json.loads(chunk.split("data: ", 1)[1])["verb"] for chunk in events]
    assert verbs == ["record_put", "request_created", "request_seen"]
    assert chunks[0] == "retry: 1000\n\n"
    ids_sent = [int(chunk.split("\n", 1)[0].removeprefix("id: ")) for chunk in events]
    assert ids_sent == list(range(start + 1, start + 4))


async def test_stream_stops_when_the_operator_signs_out(
    populated: tuple[MemoryDatabase, MemoryService, dict[str, str]],
) -> None:
    database, _memory, _ids = populated
    signed_in = iter([True, False])

    async def no_sleep(seconds: float) -> None:
        return None

    chunks = [
        chunk
        async for chunk in activity_stream(
            database, 0, still_signed_in=lambda: next(signed_in), sleep=no_sleep
        )
    ]
    assert len([chunk for chunk in chunks if chunk.startswith("id: ")]) == 7


def test_operator_sessions_expire_when_idle() -> None:
    now = [0.0]
    sessions = OperatorSessions(clock=lambda: now[0])
    cookie, _csrf = sessions.create()
    assert sessions.lookup(cookie) is not None
    now[0] += SESSION_IDLE_SECONDS + 1
    assert sessions.lookup(cookie) is None
    assert sessions.lookup(None) is None


def _app(operator: bool = True) -> Starlette:
    settings = Settings(
        credentials=(ProviderCredential("codex", _digest(AGENT_TOKEN)),),
        operator_token_sha256=_digest(OPERATOR_TOKEN) if operator else None,
    )
    return create_app(settings, embedder=FakeEmbedder())


def _client(app: Starlette, host: str = "127.0.0.1:8000") -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url=f"http://{host}", headers={"host": host}
    )


async def _sign_in(client: httpx.AsyncClient) -> None:
    response = await client.post(
        "/ui/login", json={"token": OPERATOR_TOKEN}, headers={"origin": BASE}
    )
    assert response.status_code == 200
    assert COOKIE_NAME in response.cookies
    set_cookie = response.headers["set-cookie"].lower()
    assert "httponly" in set_cookie and "samesite=strict" in set_cookie and "path=/ui" in set_cookie


async def test_control_center_needs_the_operator_token() -> None:
    app = _app()
    async with app.router.lifespan_context(app), _client(app) as client:
        page = await client.get("/ui")
        assert page.status_code == 200
        assert "Operator token" in page.text
        assert "script-src 'self'" in page.headers["content-security-policy"]
        assert (await client.get("/ui/api/world")).status_code == 401

        bearer = {"authorization": f"Bearer {AGENT_TOKEN}"}
        assert (await client.get("/ui/api/world", headers=bearer)).status_code == 401
        wrong = await client.post(
            "/ui/login", json={"token": AGENT_TOKEN}, headers={"origin": BASE}
        )
        assert wrong.status_code == 401
        no_origin = await client.post("/ui/login", json={"token": OPERATOR_TOKEN})
        assert no_origin.status_code == 403
        cross = await client.post(
            "/ui/login", json={"token": OPERATOR_TOKEN}, headers={"origin": "http://evil.test"}
        )
        assert cross.status_code == 403

        await _sign_in(client)
        page = await client.get("/ui")
        assert '<script src="/ui/static/ui.js">' in page.text
        me = (await client.get("/ui/api/me")).json()
        world = (await client.get("/ui/api/world")).json()
        assert world == {"as_of": 0, "sessions": [], "spaces": [], "requests": []}
        assert (await client.get("/ui/api/activity")).json() == {"rows": []}
        assert (await client.get("/ui/api/activity?after=1&before=2")).status_code == 400
        assert (await client.get("/ui/api/activity?limit=0")).status_code == 400
        assert (await client.get("/ui/api/requests/nope")).status_code == 404
        assert (await client.get("/ui/static/ui.js")).headers["content-type"].startswith(
            "text/javascript"
        )
        assert (await client.get("/ui/static/index.html")).status_code == 404

        refused = await client.post("/ui/logout", headers={"origin": BASE})
        assert refused.status_code == 403
        out = await client.post(
            "/ui/logout", headers={"origin": BASE, "x-polygentic-csrf": me["csrf_token"]}
        )
        assert out.status_code == 200
        client.cookies.clear()
        assert (await client.get("/ui/api/world")).status_code == 401


async def test_operator_token_does_not_open_mcp() -> None:
    app = _app()
    async with app.router.lifespan_context(app), _client(app) as client:
        response = await client.post(
            "/mcp",
            headers={
                "authorization": f"Bearer {OPERATOR_TOKEN}",
                "accept": "application/json, text/event-stream",
            },
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        )
        assert response.status_code == 401


async def test_control_center_answers_only_on_loopback_names() -> None:
    settings = Settings(
        credentials=(ProviderCredential("codex", _digest(AGENT_TOKEN)),),
        allowed_hosts=("localhost", "127.0.0.1", "::1", "box.example.ts.net"),
        operator_token_sha256=_digest(OPERATOR_TOKEN),
    )
    app = create_app(settings, embedder=FakeEmbedder())
    async with app.router.lifespan_context(app), _client(app, "box.example.ts.net") as client:
        assert (await client.get("/ui")).status_code == 404
        response = await client.post(
            "/ui/login",
            json={"token": OPERATOR_TOKEN},
            headers={"origin": "http://box.example.ts.net"},
        )
        assert response.status_code in {403, 404}


async def test_control_center_is_off_without_an_operator_credential() -> None:
    app = _app(operator=False)
    async with app.router.lifespan_context(app), _client(app) as client:
        assert "context-operator-token" in (await client.get("/ui")).text
        response = await client.post(
            "/ui/login", json={"token": OPERATOR_TOKEN}, headers={"origin": BASE}
        )
        assert response.status_code == 404


async def test_read_tools_add_activity_rows_through_the_server() -> None:
    database = MemoryDatabase()
    settings = Settings(
        credentials=(ProviderCredential("codex", _digest(AGENT_TOKEN)),),
        operator_token_sha256=_digest(OPERATOR_TOKEN),
    )
    app = create_app(settings, memory_database=database, embedder=FakeEmbedder())
    memory = MemoryService(database, FakeEmbedder())
    try:
        session = await memory.register_session("codex", "Reader", "reader")
        from fastmcp import Client
        from fastmcp.client.transports import StreamableHttpTransport

        def factory(
            headers: dict[str, str] | None = None,
            timeout: httpx.Timeout | None = None,
            auth: httpx.Auth | None = None,
            follow_redirects: bool = True,
        ) -> httpx.AsyncClient:
            return httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url=BASE,
                headers=headers,
                timeout=timeout,
                auth=auth,
                follow_redirects=follow_redirects,
            )

        transport = StreamableHttpTransport(
            f"{BASE}/mcp", auth=AGENT_TOKEN, httpx_client_factory=factory
        )
        async with app.router.lifespan_context(app), Client(transport) as client:
            await client.call_tool(
                "search_context", {"session_id": session.session_id, "query": "retry"}
            )
            await client.call_tool(
                "assemble_context",
                {"session_id": session.session_id, "task_id": "t", "query": "retry"},
            )
            async with _client(app) as browser:
                await _sign_in(browser)
                rows = (await browser.get("/ui/api/activity")).json()["rows"]
        assert [row["verb"] for row in rows] == [
            "session_registered",
            "context_searched",
            "context_assembled",
        ]
    finally:
        database.close()


def _write_credentials(path: Path, document: dict[str, object]) -> None:
    path.write_text(json.dumps(document), encoding="utf-8")
    os.chmod(path, 0o600)


def test_operator_digest_must_differ_from_provider_digests(tmp_path: Path) -> None:
    path = tmp_path / "credentials.json"
    provider = {"provider": "codex", "token_sha256": _digest(AGENT_TOKEN)}
    _write_credentials(
        path,
        {"version": 1, "credentials": [provider], "operator": {"token_sha256": _digest(AGENT_TOKEN)}},
    )
    with pytest.raises(ConfigurationError, match="differ"):
        load_credentials(path)
    _write_credentials(
        path,
        {"version": 1, "credentials": [provider], "operator": {"token_sha256": "nope"}},
    )
    with pytest.raises(ConfigurationError, match="operator"):
        load_operator_digest(path)
    _write_credentials(path, {"version": 1, "credentials": [provider]})
    assert load_operator_digest(path) is None


def test_operator_token_setup_keeps_provider_credentials(tmp_path: Path) -> None:
    config_dir = tmp_path / "polygentic"
    config_dir.mkdir(mode=0o700)
    with pytest.raises(ClientSetupError, match="context-setup"):
        prepare_operator_token(config_dir, rotate=False)
    credentials = config_dir / "credentials.json"
    provider = {"provider": "codex", "token_sha256": _digest(AGENT_TOKEN)}
    _write_credentials(credentials, {"version": 1, "credentials": [provider]})

    token_path, created = prepare_operator_token(config_dir, rotate=False)
    assert created
    token = token_path.read_text(encoding="ascii").strip()
    assert load_operator_digest(credentials) == _digest(token)
    assert load_credentials(credentials) == (ProviderCredential("codex", _digest(AGENT_TOKEN)),)
    if os.name == "posix":
        assert token_path.stat().st_mode & 0o077 == 0

    assert prepare_operator_token(config_dir, rotate=False) == (token_path, False)
    rotated_path, rotated = prepare_operator_token(config_dir, rotate=True)
    assert rotated and rotated_path.read_text(encoding="ascii").strip() != token


async def test_same_origin_allowance_covers_only_the_control_center() -> None:
    app = _app()
    async with app.router.lifespan_context(app), _client(app) as client:
        response = await client.post(
            "/mcp",
            headers={"authorization": f"Bearer {AGENT_TOKEN}", "origin": BASE},
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        )
        assert response.status_code == 403


async def test_a_revision_is_logged_but_does_not_add_a_record(
    populated: tuple[MemoryDatabase, MemoryService, dict[str, str]],
) -> None:
    database, memory, ids = populated
    first = await memory.put_context(
        provider="codex",
        session_id=ids["owner"],
        title="Draft",
        content="First draft.",
        record_type="note",
        idempotency_key="draft-1",
        space_id=ids["space"],
    )
    await memory.put_context(
        provider="codex",
        session_id=ids["owner"],
        title="Draft, revised",
        content="Second draft.",
        record_type="note",
        idempotency_key="draft-2",
        space_id=ids["space"],
        document_id=first.document_id,
        expected_revision=first.revision,
    )
    rows = database.activity_after(0, 1000)
    revisions = [
        row["record"]["revision"]  # type: ignore[index]
        for row in rows
        if row["verb"] == "record_put" and row["record"]["id"] == first.document_id  # type: ignore[index]
    ]
    assert revisions == [1, 2]
    world: dict[str, Any] = database.operator_world()
    assert world["spaces"][0]["record_count"] == 2


async def test_a_members_checkpoint_shows_in_their_room(
    populated: tuple[MemoryDatabase, MemoryService, dict[str, str]],
) -> None:
    database, memory, ids = populated
    await memory.put_checkpoint(
        provider="claude",
        session_id=ids["member"],
        task_id="review",
        content="Halfway through the retry review.",
        expected_head_revision=0,
        idempotency_key="cp-1",
    )
    world: dict[str, Any] = database.operator_world()
    checkpoint = world["spaces"][0]["checkpoint"]
    assert checkpoint is not None
    assert checkpoint["author_session_id"] == ids["member"]
    assert database.activity_after(0, 1000)[-1]["verb"] == "checkpoint_put"


async def test_a_search_of_a_space_the_session_cannot_read_names_no_space(
    populated: tuple[MemoryDatabase, MemoryService, dict[str, str]],
) -> None:
    database, memory, ids = populated
    outsider = await memory.register_session("copilot", "Outsider", "outsider")
    assert database.log_read("copilot", outsider.session_id, "context_searched", ids["space"])
    assert database.activity_after(0, 1000)[-1]["space"] is None
    assert database.log_read("claude", ids["member"], "context_searched", ids["space"])
    space = database.activity_after(0, 1000)[-1]["space"]
    assert space == {"id": ids["space"], "name": "Pairing", "type": "shared"}


async def test_backfill_matches_what_the_triggers_wrote(
    tmp_path: Path, strip_v6_schema: Callable[[sqlite3.Connection], None]
) -> None:
    data_dir = tmp_path / "full"
    database = MemoryDatabase(data_dir)
    memory = MemoryService(database, FakeEmbedder())
    ids = await _populate(memory)
    await memory.claim_request("claude", ids["member"], ids["request"])
    await memory.respond_to_request(
        provider="claude",
        session_id=ids["member"],
        request_id=ids["request"],
        outcome="completed",
        response="Fine as it is.",
    )
    await memory.revoke_membership("codex", ids["owner"], ids["space"], ids["member"])
    live = [(row["verb"], row["actor"], row["space"], row["request"]) for row in database.activity_after(0, 1000)]
    database.close()

    connection = sqlite3.connect(data_dir / "context.sqlite3")
    for (trigger,) in connection.execute(
        "SELECT name FROM sqlite_master WHERE type = 'trigger' AND name LIKE 'activity_%'"
    ).fetchall():
        connection.execute(f"DROP TRIGGER {trigger}")
    connection.execute("DROP TABLE activity")
    strip_v6_schema(connection)
    connection.execute("PRAGMA user_version = 4")
    connection.commit()
    connection.close()

    migrated = MemoryDatabase(data_dir)
    try:
        backfilled = [
            (row["verb"], row["actor"], row["space"], row["request"])
            for row in migrated.activity_after(0, 1000)
        ]
    finally:
        migrated.close()
    assert backfilled == [row for row in live if row[0] != "session_resumed"]


async def test_stream_ends_when_the_server_is_stopping(
    populated: tuple[MemoryDatabase, MemoryService, dict[str, str]],
) -> None:
    database, _memory, _ids = populated
    chunks = [
        chunk
        async for chunk in activity_stream(
            database, 0, still_signed_in=lambda: True, stopping=lambda: True
        )
    ]
    assert chunks == ["retry: 1000\n\n"]


async def test_events_route_resumes_after_last_event_id(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(control_center, "STREAM_LIFETIME_SECONDS", 0.2)
    monkeypatch.setattr(control_center, "STREAM_POLL_SECONDS", 0.05)
    database = MemoryDatabase()
    settings = Settings(
        credentials=(ProviderCredential("codex", _digest(AGENT_TOKEN)),),
        operator_token_sha256=_digest(OPERATOR_TOKEN),
    )
    app = create_app(settings, memory_database=database, embedder=FakeEmbedder())
    async with app.router.lifespan_context(app), _client(app) as client:
        assert (await client.get("/ui/events")).status_code == 401
        await _populate(MemoryService(database, FakeEmbedder()))
        await _sign_in(client)
        response = await client.get("/ui/events", headers={"last-event-id": "4"})
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert response.headers["cache-control"] == "no-store"
        sent = [
            int(line.removeprefix("id: "))
            for line in response.text.splitlines()
            if line.startswith("id: ")
        ]
        assert sent == list(range(5, database.latest_activity_id() + 1))
        bad = await client.get("/ui/events", headers={"last-event-id": "x"})
        assert bad.status_code == 400
        monkeypatch.setattr(control_center, "MAX_STREAMS", 0)
        assert (await client.get("/ui/events")).status_code == 429


async def test_a_remote_client_is_refused_even_on_a_loopback_name() -> None:
    app = _app()
    transport = httpx.ASGITransport(app=app, client=("203.0.113.5", 40000))
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=transport, base_url=BASE
    ) as client:
        assert (await client.get("/ui")).status_code == 404
        response = await client.post(
            "/ui/login", json={"token": OPERATOR_TOKEN}, headers={"origin": BASE}
        )
        assert response.status_code == 404


async def test_malformed_sign_in_and_csrf_input_is_refused_not_a_crash() -> None:
    app = _app()
    async with app.router.lifespan_context(app), _client(app) as client:
        nested = "[" * 100_000 + "]" * 100_000
        response = await client.post(
            "/ui/login",
            content=nested,
            headers={"origin": BASE, "content-type": "application/json"},
        )
        assert response.status_code == 400
        await _sign_in(client)
        response = await client.post(
            "/ui/logout", headers=[(b"origin", BASE.encode()), (b"x-polygentic-csrf", b"\xff\xfe")]
        )
        assert response.status_code == 403
