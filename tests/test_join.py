"""context-setup join: connecting a client on another machine to the hub."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tomllib
from collections.abc import Callable, Sequence
from datetime import timedelta
from pathlib import Path

import httpx
import pytest
from starlette.applications import Starlette

from context_server import join as join_module
from context_server.client_setup import ClientSetupError, _claude_server_entry
from context_server.config import ProviderCredential, Settings
from context_server.join import (
    hub_origin,
    join,
    remote_auth_headers_main,
    remote_server_path,
    remote_token_path,
)
from context_server.server import create_app
from context_server.storage import MemoryDatabase

HUB = "hub.example-tailnet.ts.net"
# httpx's ASGITransport leaves the ASGI server port empty for a default port, so these tests
# give the hub an explicit one. Tailscale Serve itself answers on 443.
PORT = 8443
ORIGIN = f"https://{HUB}:{PORT}"
FIFTEEN_MINUTES = timedelta(minutes=15)


class FakeEmbedder:
    async def embed(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        return [tuple([1.0] + [0.0] * 383) for _ in texts]


def _hub() -> tuple[Starlette, MemoryDatabase]:
    database = MemoryDatabase()
    settings = Settings(
        credentials=(ProviderCredential("codex", hashlib.sha256(b"hub").hexdigest()),),
        remote_port=PORT,
        remote_allowed_hosts=(HUB,),
    )
    return create_app(settings, memory_database=database, embedder=FakeEmbedder()), database


def _factory(app: Starlette) -> Callable[..., httpx.AsyncClient]:
    def factory(
        headers: dict[str, str] | None = None,
        timeout: httpx.Timeout | float | None = None,
        auth: httpx.Auth | None = None,
        follow_redirects: bool = True,
    ) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            headers=headers,
            timeout=timeout,
            auth=auth,
            follow_redirects=follow_redirects,
        )

    return factory


@pytest.fixture
def helper(tmp_path: Path) -> Path:
    path = tmp_path / "bin" / "context-remote-auth-headers"
    path.parent.mkdir()
    path.write_text("#!/bin/sh\n", encoding="utf-8")
    path.chmod(0o700)
    return path


@pytest.mark.asyncio
async def test_codex_joins_the_hub_as_its_machine(tmp_path: Path, helper: Path) -> None:
    app, database = _hub()
    home = tmp_path / "home"
    codex_config = home / ".codex" / "config.toml"
    async with app.router.lifespan_context(app):
        code = database.create_enrollment(
            "windows-pc", "codex", FIFTEEN_MINUTES, new_machine=True
        ).code
        machine = await join(
            "codex",
            f"{ORIGIN}/",
            code,
            home=home,
            codex_config=codex_config,
            auth_helper=helper,
            http_factory=_factory(app),
        )
        token_path = remote_token_path(home, "codex")
        token = token_path.read_text(encoding="ascii").strip()
        credential = database.machine_credential(token)
        assert credential is not None
        assert (credential.machine, credential.provider) == ("windows-pc", "codex")

    assert machine == "windows-pc"
    if os.name == "posix":
        assert token_path.stat().st_mode & 0o777 == 0o600
    assert json.loads(remote_server_path(home).read_text(encoding="utf-8")) == {
        "version": 1,
        "origin": ORIGIN,
    }
    entry = tomllib.loads(codex_config.read_text(encoding="utf-8"))["mcp_servers"]["polygentic"]
    assert entry == {"url": f"{ORIGIN}/mcp", "http_headers_helper": str(helper)}
    assert token not in codex_config.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_claude_joins_with_a_header_helper_for_this_machine(
    tmp_path: Path, helper: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configured: list[dict[str, str] | None] = []

    def configure(
        executable: str, config: Path, helper_path: Path, entry: dict[str, str] | None = None
    ) -> None:
        configured.append(entry)

    monkeypatch.setattr(join_module, "_configure_claude", configure)
    app, database = _hub()
    async with app.router.lifespan_context(app):
        code = database.create_enrollment(
            "laptop", "claude", FIFTEEN_MINUTES, new_machine=True
        ).code
        await join(
            "claude",
            ORIGIN,
            code,
            home=tmp_path / "home",
            claude_config=tmp_path / "claude.json",
            claude_executable="claude",
            auth_helper=helper,
            http_factory=_factory(app),
        )
    [entry] = configured
    assert entry is not None
    assert entry["url"] == f"{ORIGIN}/mcp"
    assert entry["headersHelper"].endswith("--provider claude")


@pytest.mark.asyncio
async def test_a_code_for_another_provider_saves_nothing(tmp_path: Path, helper: Path) -> None:
    app, database = _hub()
    home = tmp_path / "home"
    async with app.router.lifespan_context(app):
        code = database.create_enrollment(
            "windows-pc", "claude", FIFTEEN_MINUTES, new_machine=True
        ).code
        with pytest.raises(ClientSetupError, match="was for claude"):
            await join(
                "codex",
                ORIGIN,
                code,
                home=home,
                codex_config=home / "config.toml",
                auth_helper=helper,
                http_factory=_factory(app),
            )
    assert not remote_token_path(home, "claude").exists()
    assert not remote_token_path(home, "codex").exists()
    assert not (home / "config.toml").exists()


@pytest.mark.asyncio
async def test_a_refused_code_changes_nothing(tmp_path: Path, helper: Path) -> None:
    app, _database = _hub()
    home = tmp_path / "home"
    async with app.router.lifespan_context(app):
        with pytest.raises(ClientSetupError, match="refused the code"):
            await join(
                "codex",
                ORIGIN,
                "AAAA-AAAA-AAAA",
                home=home,
                codex_config=home / "config.toml",
                auth_helper=helper,
                http_factory=_factory(app),
            )
    assert not remote_server_path(home).exists()
    assert not (home / "config.toml").exists()


@pytest.mark.asyncio
async def test_a_conflicting_client_entry_is_found_before_the_code_is_spent(
    tmp_path: Path, helper: Path
) -> None:
    app, database = _hub()
    home = tmp_path / "home"
    codex_config = home / "config.toml"
    codex_config.parent.mkdir(parents=True)
    codex_config.write_text(
        '[mcp_servers.polygentic]\nurl = "http://127.0.0.1:8000/mcp"\n', encoding="utf-8"
    )
    async with app.router.lifespan_context(app):
        code = database.create_enrollment(
            "windows-pc", "codex", FIFTEEN_MINUTES, new_machine=True
        ).code
        with pytest.raises(ClientSetupError, match="different MCP server"):
            await join(
                "codex",
                ORIGIN,
                code,
                home=home,
                codex_config=codex_config,
                auth_helper=helper,
                http_factory=_factory(app),
            )
        assert database.redeem_enrollment(code) is not None


@pytest.mark.asyncio
async def test_a_machine_joins_one_hub(tmp_path: Path, helper: Path) -> None:
    app, database = _hub()
    home = tmp_path / "home"
    async with app.router.lifespan_context(app):
        code = database.create_enrollment(
            "windows-pc", "codex", FIFTEEN_MINUTES, new_machine=True
        ).code
        await join(
            "codex",
            ORIGIN,
            code,
            home=home,
            codex_config=home / "config.toml",
            auth_helper=helper,
            http_factory=_factory(app),
        )
        with pytest.raises(ClientSetupError, match="already joined the hub"):
            await join(
                "claude",
                "https://other-hub.example-tailnet.ts.net",
                "AAAA-AAAA-AAAA",
                home=home,
                claude_config=tmp_path / "claude.json",
                claude_executable="claude",
                auth_helper=helper,
                http_factory=_factory(app),
            )


@pytest.mark.asyncio
async def test_an_unreachable_hub_is_named(tmp_path: Path, helper: Path) -> None:
    def unreachable(**kwargs: object) -> httpx.AsyncClient:
        def refuse(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("no route", request=request)

        return httpx.AsyncClient(transport=httpx.MockTransport(refuse))

    with pytest.raises(ClientSetupError, match="Could not reach the hub"):
        await join(
            "codex",
            ORIGIN,
            "AAAA-AAAA-AAAA",
            home=tmp_path / "home",
            codex_config=tmp_path / "config.toml",
            auth_helper=helper,
            http_factory=unreachable,
        )


@pytest.mark.parametrize(
    "server",
    [
        f"http://{HUB}",
        f"https://{HUB}/mcp",
        f"https://user@{HUB}",
        f"https://{HUB}?x=1",
        f"https://{HUB}:notaport",
        "hub-name",
    ],
)
def test_the_hub_address_must_be_a_bare_https_origin(server: str) -> None:
    with pytest.raises(ClientSetupError):
        hub_origin(server)


def test_the_hub_address_is_normalized() -> None:
    assert hub_origin(f"  https://{HUB.upper()}/ ") == f"https://{HUB}"


def test_remote_auth_headers_prints_this_machines_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    token_path = remote_token_path(tmp_path, "claude")
    token_path.parent.mkdir(parents=True, mode=0o700)
    token_path.write_text("machine-token\n", encoding="ascii")
    token_path.chmod(0o600)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(sys, "argv", ["context-remote-auth-headers", "--provider", "claude"])

    remote_auth_headers_main()

    assert json.loads(capsys.readouterr().out) == {"Authorization": "Bearer machine-token"}


def test_windows_claude_helper_command_uses_windows_quoting() -> None:
    helper = Path("C:/Users/Joe Smith/.venv/Scripts/context-remote-auth-headers.exe")

    command = _claude_server_entry(helper, f"{ORIGIN}/mcp", windows=True)["headersHelper"]

    assert command == subprocess.list2cmdline([str(helper), "--provider", "claude"])
    assert command.startswith('"')
