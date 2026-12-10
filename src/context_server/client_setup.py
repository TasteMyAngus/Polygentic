from __future__ import annotations

import argparse
import asyncio
import hashlib
import hmac
import json
import os
import plistlib
import re
import secrets
import shlex
import shutil
import stat
import subprocess
import sys
import tomllib
from collections.abc import Sequence
from pathlib import Path

import httpx
from fastmcp import Client
from fastmcp.server import create_proxy
from mcp.shared.exceptions import McpError

from context_server import platform_support
from context_server.config import (
    EMBEDDING_MODEL,
    ConfigurationError,
    ProviderCredential,
    load_credentials,
    load_operator_digest,
)

_SERVER_LABEL = "com.polygentic.context-server"
_CODEX_SERVER_NAME = "polygentic"
_CLAUDE_SERVER_NAME = "polygentic"
_ENDPOINT = "http://127.0.0.1:8000/mcp"
_MAX_TOKEN_BYTES = 4096


class ClientSetupError(RuntimeError):
    """Raised when a local MCP client cannot be configured safely."""


def _ensure_private_directory(path: Path) -> None:
    if path.is_symlink():
        raise ClientSetupError(f"Directory must not be a symbolic link: {path}")
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    directory_stat = path.stat()
    if not stat.S_ISDIR(directory_stat.st_mode):
        raise ClientSetupError(f"Path must be a directory: {path}")
    if not platform_support.owned_by_current_user(directory_stat):
        raise ClientSetupError(f"Directory must be owned by the current user: {path}")
    if platform_support.IS_POSIX:
        os.chmod(path, 0o700)


def _check_private_file(
    path: Path,
    *,
    max_bytes: int = _MAX_TOKEN_BYTES,
    owner_only: bool = True,
) -> os.stat_result:
    if path.is_symlink():
        raise ClientSetupError(f"File must not be a symbolic link: {path}")
    try:
        file_stat = path.stat()
    except OSError as exc:
        raise ClientSetupError(f"Unable to inspect file: {path}") from exc
    if not stat.S_ISREG(file_stat.st_mode):
        raise ClientSetupError(f"Path must be a regular file: {path}")
    if not platform_support.owned_by_current_user(file_stat):
        raise ClientSetupError(f"File must be owned by the current user: {path}")
    if owner_only and platform_support.is_group_or_world_accessible(file_stat):
        raise ClientSetupError(f"File permissions must be owner-only: {path}")
    if file_stat.st_size > max_bytes:
        raise ClientSetupError(f"File is too large: {path}")
    return file_stat


def _atomic_write(path: Path, contents: bytes, *, mode: int = 0o600) -> None:
    if path.is_symlink():
        raise ClientSetupError(f"Refusing to replace a symbolic link: {path}")
    if path.exists():
        existing = path.stat()
        if not stat.S_ISREG(existing.st_mode):
            raise ClientSetupError(f"Refusing to replace a non-file path: {path}")
        if not platform_support.owned_by_current_user(existing):
            raise ClientSetupError(f"File must be owned by the current user: {path}")

    platform_support.atomic_write(path, contents, mode=mode)


def _read_client_token(path: Path) -> str:
    _check_private_file(path)
    try:
        fd = os.open(path, os.O_RDONLY | platform_support.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as token_file:
            raw_token = token_file.read(_MAX_TOKEN_BYTES + 1)
    except OSError as exc:
        raise ClientSetupError("Unable to read the private client token") from exc
    if len(raw_token) > _MAX_TOKEN_BYTES:
        raise ClientSetupError("Private client-token file is too large")
    try:
        token = raw_token.decode("ascii").strip()
    except UnicodeDecodeError as exc:
        raise ClientSetupError("Private client token must be ASCII") from exc
    if not token or any(character.isspace() for character in token):
        raise ClientSetupError("Private client-token file has an invalid value")
    return token


def _credential_entries(path: Path) -> tuple[ProviderCredential, ...]:
    if not path.exists():
        return ()
    _check_private_file(path, max_bytes=64 * 1024)
    return load_credentials(path)


def _operator_entry(path: Path) -> dict[str, str] | None:
    # Rewriting the credential file for one provider must keep the operator credential.
    if not path.exists():
        return None
    digest = load_operator_digest(path)
    return None if digest is None else {"token_sha256": digest}


def _prepare_client_token(config_dir: Path, provider: str, *, rotate: bool) -> str:
    credentials_path = config_dir / "credentials.json"
    token_path = config_dir / f"client-token-{provider}"
    if credentials_path.is_symlink() or token_path.is_symlink():
        raise ClientSetupError("Credential and client-token files must not be symbolic links")
    entries = _credential_entries(credentials_path)
    operator_entry = _operator_entry(credentials_path)
    existing_digest = next(
        (entry.token_sha256 for entry in entries if entry.provider == provider), None
    )
    client_name = provider.capitalize()

    existing_token: str | None = None
    if token_path.exists():
        existing_token = _read_client_token(token_path)
        existing_digest_matches = existing_digest is not None and hmac.compare_digest(
            hashlib.sha256(existing_token.encode("ascii")).hexdigest(), existing_digest
        )
        if existing_digest_matches and not rotate:
            return existing_token
        if not rotate:
            raise ClientSetupError(
                f"The saved {client_name} token does not match the server credential; "
                "rerun with --rotate to replace it"
            )
    elif existing_digest is not None and not rotate:
        raise ClientSetupError(
            f"A {client_name} server credential already exists without its private client token; "
            "rerun with --rotate to replace it"
        )

    token = secrets.token_urlsafe(32)
    digest = hashlib.sha256(token.encode("ascii")).hexdigest()
    updated_entries = [
        {"provider": entry.provider, "token_sha256": entry.token_sha256}
        for entry in entries
        if entry.provider != provider
    ]
    updated_entries.append({"provider": provider, "token_sha256": digest})
    credential_document: dict[str, object] = {"version": 1, "credentials": updated_entries}
    if operator_entry is not None:
        credential_document["operator"] = operator_entry
    _atomic_write(
        credentials_path,
        (json.dumps(credential_document, indent=2) + "\n").encode("utf-8"),
    )
    _atomic_write(token_path, f"{token}\n".encode("ascii"))
    return token


def _prepare_codex_token(config_dir: Path, *, rotate: bool) -> str:
    return _prepare_client_token(config_dir, "codex", rotate=rotate)


def _codex_config_path(home: Path, explicit: Path | None = None) -> Path:
    if explicit is not None:
        return explicit.expanduser()
    configured_home = os.environ.get("CODEX_HOME")
    codex_home = Path(configured_home).expanduser() if configured_home else home / ".codex"
    return codex_home / "config.toml"


def _claude_config_path(home: Path) -> Path:
    configured_home = os.environ.get("CLAUDE_CONFIG_DIR")
    config_home = Path(configured_home).expanduser() if configured_home else home
    return config_home / ".claude.json"


def _render_codex_config(
    config_path: Path, helper_path: Path, endpoint: str = _ENDPOINT
) -> bytes | None:
    _ensure_private_directory(config_path.parent)
    if config_path.is_symlink():
        raise ClientSetupError("Codex config.toml must not be a symbolic link")
    current_contents = ""
    if config_path.exists():
        _check_private_file(config_path, max_bytes=1024 * 1024, owner_only=False)
        try:
            current_contents = config_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise ClientSetupError("Unable to read Codex configuration") from exc
    try:
        configuration = tomllib.loads(current_contents)
    except tomllib.TOMLDecodeError as exc:
        raise ClientSetupError("Codex config.toml contains invalid TOML") from exc

    server_table = configuration.get("mcp_servers", {})
    if not isinstance(server_table, dict):
        raise ClientSetupError("Codex config.toml has an invalid mcp_servers table")
    existing = server_table.get(_CODEX_SERVER_NAME)
    expected = {
        "url": endpoint,
        "http_headers_helper": str(helper_path),
    }
    if existing is not None:
        if (
            isinstance(existing, dict)
            and all(existing.get(key) == value for key, value in expected.items())
            and not any(
                key in existing
                for key in (
                    "bearer_token_env_var",
                    "bearer_token",
                    "http_headers",
                    "env_http_headers",
                    "auth",
                )
            )
        ):
            return None
        raise ClientSetupError(
            "Codex already has a different MCP server named 'polygentic'; "
            "rename or remove that entry before setup"
        )

    addition = (
        f"[mcp_servers.{_CODEX_SERVER_NAME}]\n"
        f"url = {json.dumps(endpoint)}\n"
        f"http_headers_helper = {json.dumps(str(helper_path))}\n"
    )
    separator = "" if not current_contents or current_contents.endswith("\n") else "\n"
    updated_contents = f"{current_contents}{separator}\n{addition}"
    try:
        tomllib.loads(updated_contents)
    except tomllib.TOMLDecodeError as exc:
        raise ClientSetupError("Unable to add Polygentic to Codex config.toml") from exc
    return updated_contents.encode("utf-8")


def _configure_codex(config_path: Path, helper_path: Path) -> None:
    updated_contents = _render_codex_config(config_path, helper_path)
    if updated_contents is not None:
        _atomic_write(config_path, updated_contents)


# Characters that cmd.exe or a POSIX shell still acts on inside double quotes.
_WINDOWS_UNSAFE_PATH_CHARACTERS = frozenset('"%!$`')
_PLAIN_ARGUMENT = re.compile(r"[A-Za-z0-9_.=-]+")


def _windows_helper_command(helper_path: Path, arguments: Sequence[str]) -> str:
    """A command line that cmd.exe and Git Bash both read as the helper and its arguments.

    Claude Code runs headersHelper through a shell, which on Windows is cmd.exe. Inside double
    quotes cmd.exe treats ``& | < > ( ) ^`` and spaces as text but still expands ``%NAME%``
    (and ``!NAME!`` under delayed expansion), while a POSIX shell still acts on ``$``, a
    backquote and a backslash before a backslash or quote. A path with any of those is
    refused: escaping it for one shell would break it in the other.
    """
    path = str(helper_path)
    if (
        any(c in _WINDOWS_UNSAFE_PATH_CHARACTERS or ord(c) < 32 for c in path)
        or "\\\\" in path
        or path.endswith("\\")
    ):
        raise ClientSetupError(
            f"The helper path {path} contains characters that a shell would change; "
            "install Polygentic in a folder whose path has no \" % ! $ ` characters"
        )
    if not all(_PLAIN_ARGUMENT.fullmatch(argument) for argument in arguments):
        raise ValueError("helper arguments must be plain words")
    return " ".join([f'"{path}"', *arguments])


def _claude_server_entry(
    helper_path: Path, endpoint: str = _ENDPOINT, *, windows: bool = False
) -> dict[str, str]:
    # Claude Code runs headersHelper through the platform's shell, so quote for that shell.
    arguments = ["--provider", "claude"]
    helper_command = (
        _windows_helper_command(helper_path, arguments)
        if windows
        else shlex.join([str(helper_path), *arguments])
    )
    return {
        "type": "http",
        "url": endpoint,
        "headersHelper": helper_command,
    }


def _validate_claude_config(config_path: Path, server_entry: dict[str, str]) -> bool:
    if config_path.is_symlink():
        raise ClientSetupError("Claude Code user config must not be a symbolic link")
    if not config_path.exists():
        return False
    _check_private_file(config_path, max_bytes=8 * 1024 * 1024, owner_only=False)
    try:
        configuration = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ClientSetupError("Unable to read Claude Code user config") from exc
    if not isinstance(configuration, dict):
        raise ClientSetupError("Claude Code user config must be a JSON object")
    servers = configuration.get("mcpServers", {})
    if not isinstance(servers, dict):
        raise ClientSetupError("Claude Code user config has an invalid mcpServers object")
    existing = servers.get(_CLAUDE_SERVER_NAME)
    if existing is None:
        return False
    if existing == server_entry:
        return True
    raise ClientSetupError(
        "Claude Code already has a different MCP server named 'polygentic'; "
        "inspect it before changing the entry"
    )


def _configure_claude(
    claude_executable: str,
    config_path: Path,
    helper_path: Path,
    server_entry: dict[str, str] | None = None,
) -> None:
    server_entry = server_entry or _claude_server_entry(helper_path)
    if _validate_claude_config(config_path, server_entry):
        return
    result = subprocess.run(
        [
            claude_executable,
            "mcp",
            "add-json",
            "--scope",
            "user",
            _CLAUDE_SERVER_NAME,
            json.dumps(server_entry),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise ClientSetupError(
            f"Claude Code refused the MCP configuration (exit {result.returncode})"
        )


def _render_copilot_config(config_path: Path, proxy_path: Path) -> bytes | None:
    _ensure_private_directory(config_path.parent)
    configuration: dict[str, object] = {}
    if config_path.is_symlink():
        raise ClientSetupError("Copilot MCP config must not be a symbolic link")
    if config_path.exists():
        _check_private_file(config_path, max_bytes=1024 * 1024, owner_only=False)
        try:
            document = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ClientSetupError("Unable to read Copilot MCP config") from exc
        if not isinstance(document, dict):
            raise ClientSetupError("Copilot MCP config must be a JSON object")
        configuration = document
    servers = configuration.setdefault("mcpServers", {})
    if not isinstance(servers, dict):
        raise ClientSetupError("Copilot MCP config has an invalid mcpServers object")
    expected = {
        "type": "stdio",
        "command": str(proxy_path),
        "args": [],
        "tools": ["*"],
    }
    if "polygentic" in servers:
        if servers["polygentic"] == expected:
            return None
        raise ClientSetupError(
            "Copilot already has a different MCP server named 'polygentic'; "
            "inspect it before changing the entry"
        )
    servers["polygentic"] = expected
    return (json.dumps(configuration, indent=2) + "\n").encode("utf-8")


async def _authenticated_provider(token: str) -> str:
    async with Client(_ENDPOINT, auth=token, timeout=3, init_timeout=3) as client:
        result = await client.call_tool("whoami", {})
    content = result.structured_content
    if content is None or not isinstance(content.get("provider"), str):
        raise ClientSetupError("The MCP server returned an invalid whoami result")
    return str(content["provider"])


async def _wait_for_authenticated_server(
    token: str, provider: str, *, timeout: float = 30
) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    last_error: Exception | None = None
    while (remaining := deadline - loop.time()) > 0:
        try:
            async with asyncio.timeout(min(remaining, 3)):
                actual_provider = await _authenticated_provider(token)
        except (httpx.HTTPError, McpError, RuntimeError, TimeoutError) as exc:
            # FastMCP wraps connection failures in RuntimeError during initialization.
            last_error = exc
        else:
            if actual_provider != provider:
                raise ClientSetupError(
                    f"MCP whoami returned {actual_provider!r}, expected {provider!r}"
                )
            return
        await asyncio.sleep(min(0.25, max(0, deadline - loop.time())))
    raise ClientSetupError(
        f"Polygentic did not become ready for {provider} within {timeout:g} seconds; "
        "inspect the LaunchAgent and logs"
    ) from last_error


def _launch_agent_document(
    home: Path, install_root: Path, server_executable: Path
) -> dict[str, object]:
    data_dir = home / "Library/Application Support/Polygentic"
    model_cache_dir = home / "Library/Caches/Polygentic/models"
    log_dir = home / "Library/Logs/Polygentic"
    return {
        "Label": _SERVER_LABEL,
        "ProgramArguments": [str(server_executable)],
        "WorkingDirectory": str(install_root),
        "RunAtLoad": True,
        "KeepAlive": True,
        "ThrottleInterval": 30,
        "Umask": 0o077,
        "EnvironmentVariables": {
            "CONTEXT_SERVER_CREDENTIALS_FILE": str(home / ".config/polygentic/credentials.json"),
            "CONTEXT_SERVER_DATA_DIR": str(data_dir),
            "CONTEXT_SERVER_MODEL_CACHE_DIR": str(model_cache_dir),
            "CONTEXT_SERVER_EMBEDDING_MODEL": EMBEDDING_MODEL,
            "CONTEXT_SERVER_HOST": "127.0.0.1",
            "CONTEXT_SERVER_PORT": "8000",
        },
        "StandardOutPath": str(log_dir / "server.log"),
        "StandardErrorPath": str(log_dir / "server-error.log"),
    }


def _install_launch_agent(path: Path, document: dict[str, object]) -> None:
    _ensure_private_directory(path.parent)
    contents = plistlib.dumps(document, fmt=plistlib.FMT_XML, sort_keys=True)
    if path.exists():
        _validate_launch_agent(path, document)
        return
    _atomic_write(path, contents)


def _validate_launch_agent(path: Path, document: dict[str, object]) -> None:
    if path.is_symlink():
        raise ClientSetupError(f"LaunchAgent must not be a symbolic link: {path}")
    if not path.exists():
        return
    _check_private_file(path, max_bytes=64 * 1024)
    if path.read_bytes() != plistlib.dumps(document, fmt=plistlib.FMT_XML, sort_keys=True):
        raise ClientSetupError(
            f"An existing LaunchAgent differs from this setup: {path}; inspect it before replacing"
        )


def _start_launch_agent(launchctl: str, plist_path: Path) -> None:
    uid = platform_support.require_posix_uid()
    target = f"gui/{uid}/{_SERVER_LABEL}"
    status = subprocess.run(
        [launchctl, "print", target],
        capture_output=True,
        text=True,
        check=False,
    )
    if status.returncode == 0:
        action = subprocess.run(
            [launchctl, "kickstart", "-k", target],
            capture_output=True,
            text=True,
            check=False,
        )
    else:
        action = subprocess.run(
            [launchctl, "bootstrap", f"gui/{uid}", str(plist_path)],
            capture_output=True,
            text=True,
            check=False,
        )
    if action.returncode != 0:
        raise ClientSetupError(
            f"launchctl failed to start the service (exit {action.returncode}); "
            "inspect the LaunchAgent and logs"
        )
    verification = subprocess.run(
        [launchctl, "print", target],
        capture_output=True,
        text=True,
        check=False,
    )
    if verification.returncode != 0:
        raise ClientSetupError("LaunchAgent did not become visible in the user launchd domain")


def setup_codex(
    *,
    rotate: bool = False,
    home: Path | None = None,
    codex_config: Path | None = None,
    server_executable: Path | None = None,
    auth_helper: Path | None = None,
    load_agent: bool = True,
) -> None:
    user_home = Path.home() if home is None else home.expanduser()
    config_dir = user_home / ".config/polygentic"
    _ensure_private_directory(config_dir)

    resolved_server = (
        Path(sys.prefix) / "bin/context-server"
        if server_executable is None
        else server_executable.expanduser()
    )
    resolved_helper = (
        Path(sys.prefix) / "bin/context-auth-headers"
        if auth_helper is None
        else auth_helper.expanduser()
    )
    if not resolved_server.is_file() or not os.access(resolved_server, os.X_OK):
        raise ClientSetupError(f"context-server is not executable at {resolved_server}")
    if not resolved_helper.is_file() or not os.access(resolved_helper, os.X_OK):
        raise ClientSetupError(f"context-auth-headers is not executable at {resolved_helper}")
    launchctl = shutil.which("launchctl") if load_agent else None
    if load_agent and launchctl is None:
        raise ClientSetupError("launchctl is required to start the macOS user service")

    codex_path = _codex_config_path(user_home, codex_config)
    if codex_path.is_symlink():
        raise ClientSetupError("Codex config.toml must not be a symbolic link")
    install_root = Path(sys.prefix).parent
    launch_agent_path = user_home / "Library/LaunchAgents/com.polygentic.context-server.plist"
    data_dir = user_home / "Library/Application Support/Polygentic"
    model_cache_dir = user_home / "Library/Caches/Polygentic/models"
    log_dir = user_home / "Library/Logs/Polygentic"
    for directory in (data_dir, model_cache_dir, log_dir):
        _ensure_private_directory(directory)

    updated_codex_config = _render_codex_config(codex_path, resolved_helper)
    launch_agent_document = _launch_agent_document(user_home, install_root, resolved_server)
    _validate_launch_agent(launch_agent_path, launch_agent_document)

    token = _prepare_codex_token(config_dir, rotate=rotate)
    if updated_codex_config is not None:
        _atomic_write(codex_path, updated_codex_config)
    _install_launch_agent(launch_agent_path, launch_agent_document)
    if load_agent:
        assert launchctl is not None
        _start_launch_agent(launchctl, launch_agent_path)
        asyncio.run(_wait_for_authenticated_server(token, "codex"))


def setup_claude(
    *,
    rotate: bool = False,
    home: Path | None = None,
    claude_config: Path | None = None,
    claude_executable: str | None = None,
    auth_helper: Path | None = None,
    load_agent: bool = True,
) -> None:
    user_home = Path.home() if home is None else home.expanduser()
    config_dir = user_home / ".config/polygentic"
    _ensure_private_directory(config_dir)

    resolved_helper = (
        Path(sys.prefix) / "bin/context-auth-headers"
        if auth_helper is None
        else auth_helper.expanduser()
    )
    if not resolved_helper.is_file() or not os.access(resolved_helper, os.X_OK):
        raise ClientSetupError(f"context-auth-headers is not executable at {resolved_helper}")
    resolved_claude = claude_executable or shutil.which("claude")
    if resolved_claude is None:
        raise ClientSetupError("Claude Code CLI must be installed and available on PATH")

    launchctl = shutil.which("launchctl") if load_agent else None
    if load_agent and launchctl is None:
        raise ClientSetupError("launchctl is required to restart the macOS user service")
    launch_agent_path = user_home / "Library/LaunchAgents/com.polygentic.context-server.plist"
    if load_agent and not launch_agent_path.is_file():
        raise ClientSetupError(
            "The Polygentic LaunchAgent is not installed; run the Codex setup first"
        )

    user_config = (
        claude_config.expanduser() if claude_config is not None else _claude_config_path(user_home)
    )
    server_entry = _claude_server_entry(resolved_helper)
    _validate_claude_config(user_config, server_entry)
    token = _prepare_client_token(config_dir, "claude", rotate=rotate)
    _configure_claude(resolved_claude, user_config, resolved_helper)
    if load_agent:
        assert launchctl is not None
        _start_launch_agent(launchctl, launch_agent_path)
        asyncio.run(_wait_for_authenticated_server(token, "claude"))


def setup_copilot(
    *,
    rotate: bool = False,
    home: Path | None = None,
    copilot_config: Path | None = None,
    proxy_executable: Path | None = None,
    load_agent: bool = True,
) -> None:
    user_home = Path.home() if home is None else home.expanduser()
    config_dir = user_home / ".config/polygentic"
    resolved_proxy = (
        Path(sys.prefix) / "bin/context-copilot-proxy"
        if proxy_executable is None
        else proxy_executable.expanduser()
    )
    if not resolved_proxy.is_file() or not os.access(resolved_proxy, os.X_OK):
        raise ClientSetupError(f"context-copilot-proxy is not executable at {resolved_proxy}")
    launchctl = shutil.which("launchctl") if load_agent else None
    if load_agent and launchctl is None:
        raise ClientSetupError("launchctl is required to restart the macOS user service")
    launch_agent_path = user_home / "Library/LaunchAgents/com.polygentic.context-server.plist"
    if load_agent and not launch_agent_path.is_file():
        raise ClientSetupError(
            "The Polygentic LaunchAgent is not installed; run the Codex setup first"
        )
    copilot_home = Path(os.environ.get("COPILOT_HOME", str(user_home / ".copilot"))).expanduser()
    config_path = copilot_config.expanduser() if copilot_config else copilot_home / "mcp-config.json"
    updated = _render_copilot_config(config_path, resolved_proxy)
    _ensure_private_directory(config_dir)
    token = _prepare_client_token(config_dir, "copilot", rotate=rotate)
    if updated is not None:
        _atomic_write(config_path, updated)
    if load_agent:
        assert launchctl is not None
        _start_launch_agent(launchctl, launch_agent_path)
        asyncio.run(_wait_for_authenticated_server(token, "copilot"))


def copilot_proxy_main() -> None:
    token_path = Path.home() / ".config/polygentic/client-token-copilot"
    try:
        token = _read_client_token(token_path)
    except ClientSetupError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    proxy = create_proxy(Client(_ENDPOINT, auth=token), name="Polygentic")
    proxy.run(transport="stdio", show_banner=False)


def auth_headers_main() -> None:
    parser = argparse.ArgumentParser(
        description="Internal MCP helper; prints a protected Polygentic auth header."
    )
    parser.add_argument("--provider", choices=("codex", "claude", "copilot"), default="codex")
    args = parser.parse_args()
    token_path = Path.home() / ".config/polygentic" / f"client-token-{args.provider}"
    try:
        token = _read_client_token(token_path)
    except ClientSetupError as exc:
        parser.exit(1, f"error: {exc}\n")
    print(json.dumps({"Authorization": f"Bearer {token}"}))


def setup_main() -> None:
    if sys.argv[1:2] == ["join"]:
        # Joining a hub from another machine works on any platform and starts no service.
        from context_server.join import join_main

        join_main(sys.argv[2:])
        return
    parser = argparse.ArgumentParser(
        description=(
            "Configure a local MCP client and start the private loopback Polygentic service "
            "with owner-only credentials."
        ),
        epilog=(
            "To connect this machine to a Polygentic hub on another machine instead, run "
            "context-setup join {claude,codex} --server https://HUB (see context-setup join "
            "--help)."
        ),
    )
    parser.add_argument("client", choices=("codex", "claude", "copilot"))
    parser.add_argument(
        "--rotate",
        action="store_true",
        help="Replace the selected provider token if its private client token is unavailable.",
    )
    args = parser.parse_args()
    if sys.platform != "darwin":
        parser.exit(1, "error: automated client setup currently supports macOS only\n")
    try:
        if args.client == "codex":
            if shutil.which("codex") is None:
                parser.exit(1, "error: Codex CLI must be installed and available on PATH\n")
            setup_codex(rotate=args.rotate)
        elif args.client == "claude":
            setup_claude(rotate=args.rotate)
        else:
            if shutil.which("copilot") is None:
                parser.exit(1, "error: Copilot CLI must be installed and available on PATH\n")
            setup_copilot(rotate=args.rotate)
    except (ClientSetupError, ConfigurationError, OSError) as exc:
        parser.exit(1, f"error: {exc}\n")
    print(f"{args.client.capitalize()} is connected to Polygentic on loopback.")


def prepare_operator_token(config_dir: Path, *, rotate: bool) -> tuple[Path, bool]:
    """Make sure the control center has an operator token; return its file and whether it is new.

    The operator token is separate from every provider token. Only its SHA-256 digest goes
    into the server's credential file, beside the provider entries, which are kept as they are.
    """
    credentials_path = config_dir / "credentials.json"
    token_path = config_dir / "operator-token"
    if credentials_path.is_symlink() or token_path.is_symlink():
        raise ClientSetupError("Credential and operator-token files must not be symbolic links")
    if not credentials_path.exists():
        raise ClientSetupError(
            "No server credential file yet; connect an agent client with context-setup first"
        )
    _ensure_private_directory(config_dir)
    _check_private_file(credentials_path, max_bytes=64 * 1024)
    providers = load_credentials(credentials_path)
    existing_digest = load_operator_digest(credentials_path)
    if token_path.exists() and existing_digest is not None and not rotate:
        token = _read_client_token(token_path)
        if hmac.compare_digest(
            hashlib.sha256(token.encode("ascii")).hexdigest(), existing_digest
        ):
            return token_path, False
        raise ClientSetupError(
            "The saved operator token does not match the server credential; "
            "rerun with --rotate to replace it"
        )
    if existing_digest is not None and not rotate:
        raise ClientSetupError(
            "An operator credential already exists without its private token file; "
            "rerun with --rotate to replace it"
        )
    token = secrets.token_urlsafe(32)
    document = {
        "version": 1,
        "credentials": [
            {"provider": entry.provider, "token_sha256": entry.token_sha256}
            for entry in providers
        ],
        "operator": {"token_sha256": hashlib.sha256(token.encode("ascii")).hexdigest()},
    }
    # Token first: if the credential write then fails, a rerun simply makes a new token,
    # whereas a digest without its token would need --rotate.
    _atomic_write(token_path, f"{token}\n".encode("ascii"))
    _atomic_write(credentials_path, (json.dumps(document, indent=2) + "\n").encode("utf-8"))
    return token_path, True


def operator_token_main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Create the operator token that signs you in to the Polygentic control center. "
            "Agent tokens never open the control center."
        )
    )
    parser.add_argument(
        "--rotate", action="store_true", help="Replace the operator token, signing out every page."
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=Path.home() / ".config/polygentic",
        help="Directory holding credentials.json (default: ~/.config/polygentic).",
    )
    args = parser.parse_args()
    try:
        token_path, created = prepare_operator_token(args.config_dir.expanduser(), rotate=args.rotate)
    except (ClientSetupError, ConfigurationError, OSError) as exc:
        parser.exit(1, f"error: {exc}\n")
    if created:
        print(f"Operator token written to {token_path}.")
        print("Restart the server so it loads the new credential, then sign in at /ui.")
    else:
        print(f"The operator token is already set up in {token_path}.")
