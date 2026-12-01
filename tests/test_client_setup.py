from __future__ import annotations

import asyncio
import hashlib
import json
import os
import plistlib
import shlex
import stat
import subprocess
import tomllib
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest

from context_server.client_setup import (
    ClientSetupError,
    _atomic_write,
    _claude_server_entry,
    _read_client_token,
    _wait_for_authenticated_server,
    auth_headers_main,
    setup_claude,
    setup_codex,
    setup_copilot,
)


def _create_executables(tmp_path: Path) -> tuple[Path, Path]:
    server = tmp_path / "bin" / "context-server"
    helper = tmp_path / "bin" / "context-auth-headers"
    server.parent.mkdir()
    server.write_text("#!/bin/sh\n", encoding="utf-8")
    helper.write_text("#!/bin/sh\n", encoding="utf-8")
    server.chmod(0o700)
    helper.chmod(0o700)
    return server, helper


def test_setup_codex_creates_private_auth_files_config_and_loopback_agent(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    config_path = tmp_path / "codex" / "config.toml"
    config_path.parent.mkdir()
    config_path.write_text('[model]\nmodel = "test-model"\n', encoding="utf-8")
    server, helper = _create_executables(tmp_path)

    setup_codex(
        home=home,
        codex_config=config_path,
        server_executable=server,
        auth_helper=helper,
        load_agent=False,
    )

    config_dir = home / ".config/polygentic"
    credentials = json.loads((config_dir / "credentials.json").read_text(encoding="utf-8"))
    token_path = config_dir / "client-token-codex"
    token = _read_client_token(token_path)
    assert credentials["version"] == 1
    assert credentials["credentials"] == [
        {
            "provider": "codex",
            "token_sha256": hashlib.sha256(token.encode("ascii")).hexdigest(),
        }
    ]
    if os.name == "posix":
        assert stat.S_IMODE((config_dir / "credentials.json").stat().st_mode) == 0o600
        assert stat.S_IMODE(token_path.stat().st_mode) == 0o600

    codex_config = tomllib.loads(config_path.read_text(encoding="utf-8"))
    assert codex_config["model"]["model"] == "test-model"
    assert codex_config["mcp_servers"]["polygentic"] == {
        "url": "http://127.0.0.1:8000/mcp",
        "http_headers_helper": str(helper),
    }
    if os.name == "posix":
        assert stat.S_IMODE(config_path.stat().st_mode) == 0o600
    assert token not in config_path.read_text(encoding="utf-8")

    agent_path = home / "Library/LaunchAgents/com.polygentic.context-server.plist"
    agent = plistlib.loads(agent_path.read_bytes())
    assert agent["ProgramArguments"] == [str(server)]
    assert agent["EnvironmentVariables"]["CONTEXT_SERVER_HOST"] == "127.0.0.1"
    assert agent["EnvironmentVariables"]["CONTEXT_SERVER_CREDENTIALS_FILE"] == str(
        config_dir / "credentials.json"
    )
    assert token not in agent_path.read_text(encoding="utf-8")
    if os.name == "posix":
        assert stat.S_IMODE(agent_path.stat().st_mode) == 0o600


def test_setup_codex_is_idempotent_and_requires_explicit_rotation(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    config_path = tmp_path / "codex" / "config.toml"
    server, helper = _create_executables(tmp_path)
    kwargs = {
        "home": home,
        "codex_config": config_path,
        "server_executable": server,
        "auth_helper": helper,
        "load_agent": False,
    }

    setup_codex(**kwargs)
    token_path = home / ".config/polygentic/client-token-codex"
    original_token = _read_client_token(token_path)
    setup_codex(**kwargs)
    assert _read_client_token(token_path) == original_token
    assert config_path.read_text(encoding="utf-8").count("[mcp_servers.polygentic]") == 1

    token_path.unlink()
    with pytest.raises(ClientSetupError, match="without its private client token"):
        setup_codex(**kwargs)

    setup_codex(**kwargs, rotate=True)
    assert _read_client_token(token_path) != original_token


def test_setup_codex_preserves_credentials_for_other_providers(tmp_path: Path) -> None:
    home = tmp_path / "home"
    config_dir = home / ".config/polygentic"
    config_dir.mkdir(parents=True)
    credentials_path = config_dir / "credentials.json"
    credentials_path.write_text(
        json.dumps(
            {
                "version": 1,
                "credentials": [{"provider": "claude", "token_sha256": "a" * 64}],
            }
        ),
        encoding="utf-8",
    )
    credentials_path.chmod(0o600)
    config_path = tmp_path / "codex" / "config.toml"
    server, helper = _create_executables(tmp_path)

    setup_codex(
        home=home,
        codex_config=config_path,
        server_executable=server,
        auth_helper=helper,
        load_agent=False,
    )

    credentials = json.loads(credentials_path.read_text(encoding="utf-8"))
    assert {entry["provider"] for entry in credentials["credentials"]} == {
        "claude",
        "codex",
    }


def test_setup_claude_uses_private_dynamic_header_helper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    config_path = home / ".claude.json"
    config_path.parent.mkdir(parents=True)
    config_path.write_text('{"projects": {}}\n', encoding="utf-8")
    config_path.chmod(0o600)
    _, helper = _create_executables(tmp_path)
    commands: list[list[str]] = []

    def fake_run(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        document = json.loads(config_path.read_text(encoding="utf-8"))
        document.setdefault("mcpServers", {})["polygentic"] = json.loads(command[-1])
        config_path.write_text(json.dumps(document), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr("context_server.client_setup.subprocess.run", fake_run)
    kwargs = {
        "home": home,
        "claude_config": config_path,
        "claude_executable": "/usr/bin/claude",
        "auth_helper": helper,
        "load_agent": False,
    }

    setup_claude(**kwargs)
    token_path = home / ".config/polygentic/client-token-claude"
    token = _read_client_token(token_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    server_entry = config["mcpServers"]["polygentic"]
    assert server_entry["type"] == "http"
    assert server_entry["url"] == "http://127.0.0.1:8000/mcp"
    assert set(server_entry) == {"type", "url", "headersHelper"}
    if os.name == "posix":
        # setup_claude quotes the helper path for a POSIX shell. A Windows path
        # would come back single-quoted, which that shell syntax does not apply
        # to -- and context-setup refuses to run off macOS anyway (setup_main).
        assert server_entry["headersHelper"] == f"{helper} --provider claude"
    else:
        assert server_entry["headersHelper"].endswith(" --provider claude")
        assert str(helper) in server_entry["headersHelper"]
    assert token not in config_path.read_text(encoding="utf-8")
    if os.name == "posix":
        assert stat.S_IMODE(token_path.stat().st_mode) == 0o600

    setup_claude(**kwargs)
    assert len(commands) == 1
    assert _read_client_token(token_path) == token


def test_codex_setup_refuses_to_overwrite_an_existing_server_config(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "codex" / "config.toml"
    config_path.parent.mkdir()
    config_path.write_text(
        '[mcp_servers.polygentic]\nurl = "http://127.0.0.1:9000/mcp"\n',
        encoding="utf-8",
    )
    server, helper = _create_executables(tmp_path)
    home = tmp_path / "home"

    with pytest.raises(ClientSetupError, match="different MCP server"):
        setup_codex(
            home=home,
            codex_config=config_path,
            server_executable=server,
            auth_helper=helper,
            load_agent=False,
        )
    assert not (home / ".config/polygentic/credentials.json").exists()


@pytest.mark.parametrize("provider", ("codex", "claude", "copilot"))
def test_auth_helper_emits_authorization_header_for_provider(
    provider: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    token_path = tmp_path / f".config/polygentic/client-token-{provider}"
    token_path.parent.mkdir(parents=True)
    token_path.write_text("test-token\n", encoding="ascii")
    token_path.chmod(0o600)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr("sys.argv", ["context-auth-headers", "--provider", provider])

    auth_headers_main()

    assert json.loads(capsys.readouterr().out) == {"Authorization": "Bearer test-token"}


@pytest.mark.skipif(os.name != "posix", reason="POSIX file permissions are unavailable")
def test_auth_helper_rejects_broad_token_file_permissions(tmp_path: Path) -> None:
    token_path = tmp_path / "client-token"
    token_path.write_text("test-token\n", encoding="ascii")
    token_path.chmod(0o644)

    with pytest.raises(ClientSetupError, match="owner-only"):
        _read_client_token(token_path)


def test_setup_copilot_preserves_config_and_keeps_token_out_of_config(tmp_path: Path) -> None:
    home = tmp_path / "home"
    config_path = home / ".copilot/mcp-config.json"
    config_path.parent.mkdir(parents=True)
    other_server = {"type": "http", "url": "http://localhost:9000/mcp"}
    config_path.write_text(
        json.dumps({"mcpServers": {"other": other_server}}), encoding="utf-8"
    )
    _, proxy = _create_executables(tmp_path)
    kwargs = {
        "home": home,
        "copilot_config": config_path,
        "proxy_executable": proxy,
        "load_agent": False,
    }

    setup_copilot(**kwargs)
    token_path = home / ".config/polygentic/client-token-copilot"
    token = _read_client_token(token_path)
    first_contents = config_path.read_text(encoding="utf-8")
    configuration = json.loads(first_contents)
    assert configuration["mcpServers"]["other"] == other_server
    assert configuration["mcpServers"]["polygentic"] == {
        "type": "stdio",
        "command": str(proxy),
        "args": [],
        "tools": ["*"],
    }
    credentials = json.loads(
        (home / ".config/polygentic/credentials.json").read_text(encoding="utf-8")
    )
    assert credentials["credentials"] == [
        {"provider": "copilot", "token_sha256": hashlib.sha256(token.encode()).hexdigest()}
    ]
    assert token not in first_contents
    if os.name == "posix":
        assert stat.S_IMODE(token_path.stat().st_mode) == 0o600

    setup_copilot(**kwargs)
    assert _read_client_token(token_path) == token
    assert config_path.read_text(encoding="utf-8") == first_contents


@pytest.mark.parametrize(
    "contents",
    (
        "{",
        "[]",
        '{"mcpServers":[]}',
        '{"mcpServers":{"polygentic":{"url":"http://localhost:9000/mcp"}}}',
    ),
)
def test_setup_copilot_rejects_invalid_or_conflicting_config_before_credentials(
    tmp_path: Path, contents: str
) -> None:
    home = tmp_path / "home"
    config_path = tmp_path / "mcp-config.json"
    config_path.write_text(contents, encoding="utf-8")
    _, proxy = _create_executables(tmp_path)

    with pytest.raises(ClientSetupError):
        setup_copilot(
            home=home,
            copilot_config=config_path,
            proxy_executable=proxy,
            load_agent=False,
        )

    assert config_path.read_text(encoding="utf-8") == contents
    assert not (home / ".config/polygentic/credentials.json").exists()


async def test_readiness_waits_through_connection_and_credential_reload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = httpx.Request("POST", "http://127.0.0.1:8000/mcp")
    probe = AsyncMock(
        side_effect=[
            RuntimeError("Client failed to connect"),
            httpx.HTTPStatusError(
                "Unauthorized",
                request=request,
                response=httpx.Response(401, request=request),
            ),
            "claude",
        ]
    )
    monkeypatch.setattr("context_server.client_setup._authenticated_provider", probe)

    await _wait_for_authenticated_server("synthetic-token", "claude", timeout=2)

    assert probe.await_count == 3


async def test_readiness_times_out_instead_of_reporting_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probe = AsyncMock(side_effect=httpx.ConnectError("Connection refused"))
    monkeypatch.setattr("context_server.client_setup._authenticated_provider", probe)

    with pytest.raises(ClientSetupError, match="did not become ready"):
        await _wait_for_authenticated_server("synthetic-token", "codex", timeout=0.01)


async def test_readiness_bounds_a_hanging_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    async def stalled_probe(_token: str) -> str:
        await asyncio.sleep(10)
        return "codex"

    monkeypatch.setattr("context_server.client_setup._authenticated_provider", stalled_probe)
    with pytest.raises(ClientSetupError, match="did not become ready"):
        await _wait_for_authenticated_server("synthetic-token", "codex", timeout=0.01)


async def test_readiness_rejects_the_wrong_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    probe = AsyncMock(return_value="claude")
    monkeypatch.setattr("context_server.client_setup._authenticated_provider", probe)

    with pytest.raises(ClientSetupError, match="expected 'codex'"):
        await _wait_for_authenticated_server("synthetic-token", "codex")
    assert probe.await_count == 1


@pytest.mark.parametrize("provider", ("codex", "claude", "copilot"))
def test_setup_does_not_succeed_until_authenticated_readiness(
    provider: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    server, helper = _create_executables(tmp_path)
    if provider != "codex":
        agent_path = home / "Library/LaunchAgents/com.polygentic.context-server.plist"
        agent_path.parent.mkdir(parents=True)
        agent_path.write_text("", encoding="utf-8")
    starts: list[Path] = []
    probe = AsyncMock(side_effect=ClientSetupError("synthetic readiness failure"))
    monkeypatch.setattr("context_server.client_setup.shutil.which", lambda _: "/usr/bin/launchctl")
    monkeypatch.setattr(
        "context_server.client_setup._start_launch_agent",
        lambda _command, path: starts.append(path),
    )
    monkeypatch.setattr("context_server.client_setup._wait_for_authenticated_server", probe)
    monkeypatch.setattr("context_server.client_setup._configure_claude", lambda *_args: None)

    with pytest.raises(ClientSetupError, match="synthetic readiness failure"):
        if provider == "codex":
            setup_codex(
                home=home,
                codex_config=tmp_path / "codex/config.toml",
                server_executable=server,
                auth_helper=helper,
            )
        elif provider == "claude":
            setup_claude(home=home, claude_config=home / ".claude.json", auth_helper=helper)
        else:
            setup_copilot(
                home=home,
                copilot_config=tmp_path / "copilot/mcp-config.json",
                proxy_executable=helper,
            )

    assert len(starts) == 1
    probe.assert_awaited_once_with(
        _read_client_token(home / f".config/polygentic/client-token-{provider}"), provider
    )


def test_atomic_write_fsyncs_the_file_before_replacing_and_the_directory_after(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pin the durability order, which nothing else in the suite asserted.

    Reducing either fsync to a no-op, or moving ``os.replace`` ahead of the
    file fsync, leaves every other assertion about these files green: the
    contents are already in the page cache and every reader goes back through
    the same filesystem. Only the call order distinguishes a durable write from
    one that merely looks durable.
    """
    events: list[str] = []
    real_fsync = os.fsync
    real_replace = os.replace

    def recording_fsync(fd: int) -> None:
        events.append("fsync")
        real_fsync(fd)

    def recording_replace(src: str | Path, dst: str | Path) -> None:
        events.append("replace")
        real_replace(src, dst)

    monkeypatch.setattr(os, "fsync", recording_fsync)
    monkeypatch.setattr(os, "replace", recording_replace)

    target = tmp_path / "durable.json"
    _atomic_write(target, b"{}\n")

    assert target.read_bytes() == b"{}\n"
    if os.name == "posix":
        assert events == ["fsync", "replace", "fsync"]
    else:
        # fsync_directory is a documented no-op on Windows, which cannot open a
        # directory as a descriptor. The file fsync and the replace still run.
        assert events == ["fsync", "replace"]


@pytest.mark.skipif(os.name != "posix", reason="quoting for a POSIX shell")
def test_claude_server_entry_quotes_a_helper_path_that_needs_quoting() -> None:
    """The quoting is invisible on a pytest tmp_path, which needs none.

    Every character in a tmp_path is in ``shlex.quote``'s safe set, so it
    returns the path unchanged and the headersHelper assertion elsewhere in
    this file passes with the quoting removed. A path containing a space is
    what makes the call load-bearing. ``shlex.split`` round-tripping is the
    property that matters: the client has to recover the original path.
    """
    helper = Path("/opt/My Tools/context-auth-headers")

    command = _claude_server_entry(helper)["headersHelper"]

    assert command == "'/opt/My Tools/context-auth-headers' --provider claude"
    assert shlex.split(command) == [str(helper), "--provider", "claude"]
