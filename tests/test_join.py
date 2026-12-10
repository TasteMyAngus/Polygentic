"""context-setup join: connecting a client on another machine to the hub."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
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
from context_server.client_setup import (
    ClientSetupError,
    _windows_helper_command,
)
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


class FakeClaude:
    """Stands in for the claude CLI that _configure_claude runs."""

    def __init__(self, returncode: int = 0) -> None:
        self.calls: list[list[str]] = []
        self.returncode = returncode

    def run(self, arguments: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        self.calls.append(arguments)
        return subprocess.CompletedProcess(arguments, self.returncode, "", "")


@pytest.mark.asyncio
async def test_claude_joins_with_a_header_helper_for_this_machine(
    tmp_path: Path, helper: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    claude = FakeClaude()
    monkeypatch.setattr("context_server.client_setup.subprocess.run", claude.run)
    app, database = _hub()
    async with app.router.lifespan_context(app):
        code = database.create_enrollment(
            "laptop", "claude", FIFTEEN_MINUTES, new_machine=True
        ).code
        machine = await join(
            "claude",
            ORIGIN,
            code,
            home=tmp_path / "home",
            claude_config=tmp_path / "claude.json",
            claude_executable="/usr/local/bin/claude",
            auth_helper=helper,
            http_factory=_factory(app),
        )
    assert machine == "laptop"
    [arguments] = claude.calls
    assert arguments[:6] == [
        "/usr/local/bin/claude",
        "mcp",
        "add-json",
        "--scope",
        "user",
        "polygentic",
    ]
    entry = json.loads(arguments[6])
    expected_helper = (
        _windows_helper_command(helper, ["--provider", "claude"])
        if sys.platform == "win32"
        else shlex.join([str(helper), "--provider", "claude"])
    )
    assert entry == {"type": "http", "url": f"{ORIGIN}/mcp", "headersHelper": expected_helper}
    token = remote_token_path(tmp_path / "home", "claude").read_text(encoding="ascii").strip()
    assert token not in arguments[6]


@pytest.mark.asyncio
async def test_a_code_for_another_provider_is_kept_for_that_provider(
    tmp_path: Path, helper: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, database = _hub()
    home = tmp_path / "home"
    claude = FakeClaude()
    monkeypatch.setattr("context_server.client_setup.subprocess.run", claude.run)
    async with app.router.lifespan_context(app):
        code = database.create_enrollment(
            "windows-pc", "claude", FIFTEEN_MINUTES, new_machine=True
        ).code
        with pytest.raises(ClientSetupError, match="was for claude.*join claude --server"):
            await join(
                "codex",
                ORIGIN,
                code,
                home=home,
                codex_config=home / "config.toml",
                auth_helper=helper,
                http_factory=_factory(app),
            )
        assert not remote_token_path(home, "codex").exists()
        assert not (home / "config.toml").exists()

        # The spent code's token finishes the Claude join without a new code.
        machine = await join(
            "claude",
            ORIGIN,
            None,
            home=home,
            claude_config=tmp_path / "claude.json",
            claude_executable="claude",
            auth_helper=helper,
            http_factory=_factory(app),
        )
    assert machine == "windows-pc"
    assert len(claude.calls) == 1


@pytest.mark.asyncio
async def test_a_join_that_fails_after_the_code_is_spent_can_be_finished(
    tmp_path: Path, helper: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, database = _hub()
    home = tmp_path / "home"
    refusing = FakeClaude(returncode=1)
    monkeypatch.setattr("context_server.client_setup.subprocess.run", refusing.run)
    real_whoami = join_module._whoami
    whoami_failures = [ClientSetupError("The hub did not accept this machine's token")]

    async def flaky_whoami(*args: object, **kwargs: object) -> dict[str, object]:
        if whoami_failures:
            raise whoami_failures.pop()
        return await real_whoami(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(join_module, "_whoami", flaky_whoami)
    options = {
        "home": home,
        "claude_config": tmp_path / "claude.json",
        "claude_executable": "claude",
        "auth_helper": helper,
        "http_factory": _factory(app),
    }
    async with app.router.lifespan_context(app):
        code = database.create_enrollment(
            "windows-pc", "claude", FIFTEEN_MINUTES, new_machine=True
        ).code
        with pytest.raises(ClientSetupError, match="token is saved.*join claude --server"):
            await join("claude", ORIGIN, code, **options)  # type: ignore[arg-type]
        assert refusing.calls == []
        assert remote_token_path(home, "claude").exists()

        with pytest.raises(ClientSetupError, match="refused the MCP configuration.*saved"):
            await join("claude", ORIGIN, None, **options)  # type: ignore[arg-type]
        assert len(refusing.calls) == 1

        working = FakeClaude()
        monkeypatch.setattr("context_server.client_setup.subprocess.run", working.run)
        machine = await join("claude", ORIGIN, None, **options)  # type: ignore[arg-type]
    assert machine == "windows-pc"
    assert len(working.calls) == 1


@pytest.mark.asyncio
async def test_finishing_a_join_needs_a_saved_token(tmp_path: Path, helper: Path) -> None:
    with pytest.raises(ClientSetupError, match="no saved codex token"):
        await join(
            "codex",
            ORIGIN,
            None,
            home=tmp_path / "home",
            codex_config=tmp_path / "config.toml",
            auth_helper=helper,
        )


@pytest.mark.skipif(os.name != "posix", reason="execute permission is a POSIX mode bit")
@pytest.mark.asyncio
async def test_a_helper_that_cannot_run_is_found_before_the_code_is_spent(
    tmp_path: Path, helper: Path
) -> None:
    helper.chmod(0o600)
    with pytest.raises(ClientSetupError, match="not installed as a program"):
        await join(
            "codex",
            ORIGIN,
            "AAAA-AAAA-AAAA",
            home=tmp_path / "home",
            codex_config=tmp_path / "config.toml",
            auth_helper=helper,
        )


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
        'https://hu"b.example',
        "https://R&D.example",
        "https://hub..example",
        "https://-hub.example",
        "https://[::1]",
        "https://hüb.example",
    ],
)
def test_the_hub_address_must_be_a_bare_https_origin(server: str) -> None:
    with pytest.raises(ClientSetupError):
        hub_origin(server)


def test_the_hub_address_is_normalized() -> None:
    assert hub_origin(f"  https://{HUB.upper()}/ ") == f"https://{HUB}"
    assert hub_origin(f"https://{HUB}:443") == f"https://{HUB}"
    assert hub_origin(f"https://{HUB}.") == f"https://{HUB}"
    assert hub_origin(f"https://{HUB}.:8443") == f"https://{HUB}:8443"


@pytest.mark.asyncio
async def test_a_host_name_the_network_cannot_encode_is_reported(
    tmp_path: Path, helper: Path
) -> None:
    with pytest.raises(ClientSetupError, match="Could not reach the hub"):
        await join(
            "codex",
            "https://xn--a.example",
            "AAAA-AAAA-AAAA",
            home=tmp_path / "home",
            codex_config=tmp_path / "config.toml",
            auth_helper=helper,
        )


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


@pytest.mark.parametrize(
    "path",
    [
        r"C:\Users\%USERNAME%\Scripts\helper.exe",
        r"C:\Users\Joe!\Scripts\helper.exe",
        r"C:\Users\Joe\"x\helper.exe",
        r"C:\Users\$HOME\helper.exe",
        r"C:\Users\`x`\helper.exe",
        r"\\server\share\helper.exe",
        "C:\\Users\\Joe\nx\\helper.exe",
    ],
)
def test_a_windows_helper_path_a_shell_would_change_is_refused(path: str) -> None:
    with pytest.raises(ClientSetupError, match="characters that a shell would change"):
        _windows_helper_command(Path(path), ["--provider", "claude"])


def test_a_windows_helper_command_quotes_the_path_for_cmd_and_bash() -> None:
    command = _windows_helper_command(
        Path(r"C:\Users\R&D (x) ^y\Scripts\helper.exe"), ["--provider", "claude"]
    )
    assert command == r'"C:\Users\R&D (x) ^y\Scripts\helper.exe" --provider claude'


def _run_through_shells(command: str, cwd: Path) -> list[list[str]]:
    """Run a command line the way Claude Code runs headersHelper on Windows, and in Git Bash."""
    outputs = []
    # Node's child_process runs a shell command as: cmd.exe /d /s /c "<command>"
    cmd = subprocess.run(
        f'cmd.exe /d /s /c "{command}"', cwd=cwd, capture_output=True, text=True, check=True
    )
    outputs.append(json.loads(cmd.stdout))
    git_bash = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Git/bin/bash.exe"
    if git_bash.is_file():
        bash = subprocess.run(
            [str(git_bash), "-c", command], cwd=cwd, capture_output=True, text=True, check=True
        )
        outputs.append(json.loads(bash.stdout))
    return outputs


def test_a_windows_helper_command_runs_through_cmd_from_an_awkward_folder(
    tmp_path: Path,
) -> None:
    if sys.platform != "win32":
        pytest.skip("runs the command through cmd.exe")
    else:
        # A virtual environment, like the one the real helper lives in, in a folder whose
        # name is full of cmd.exe metacharacters.
        awkward = tmp_path / "R&D (x) ^y;z"
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(awkward)], check=True)
        interpreter = awkward / "Scripts" / "python.exe"
        assert interpreter.is_file()
        (tmp_path / "probe.py").write_text(
            "import json, sys\nprint(json.dumps(sys.argv[1:]))\n", encoding="utf-8"
        )

        command = _windows_helper_command(interpreter, ["probe.py", "--provider", "claude"])

        for arguments in _run_through_shells(command, tmp_path):
            assert arguments == ["--provider", "claude"]


def test_join_main_asks_for_the_code_unless_a_saved_token_can_finish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[str | None] = []

    async def fake_join(client: str, server: str, code: str | None) -> str:
        calls.append(code)
        return "windows-pc"

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(join_module, "join", fake_join)
    monkeypatch.setattr("context_server.join.getpass.getpass", lambda prompt: " ABCD-EFGH-JKMN ")

    join_module.join_main(["claude", "--server", ORIGIN])

    remote_token_path(tmp_path, "claude").parent.mkdir(parents=True, mode=0o700)
    for path, text in (
        (remote_token_path(tmp_path, "claude"), "token\n"),
        (remote_server_path(tmp_path), json.dumps({"version": 1, "origin": ORIGIN})),
    ):
        path.write_text(text, encoding="utf-8")
        path.chmod(0o600)
    join_module.join_main(["claude", "--server", ORIGIN])
    join_module.join_main(["claude", "--server", ORIGIN, "--code", "PQRS-TVWX-YZ23"])

    assert calls == ["ABCD-EFGH-JKMN", None, "PQRS-TVWX-YZ23"]
    assert "Claude on windows-pc is connected" in capsys.readouterr().out
