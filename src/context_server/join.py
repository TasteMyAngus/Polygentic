"""context-setup join: connect an agent client on another machine to a Polygentic hub.

The hub's operator runs ``context-machine add`` there and reads out a one-time code. On the
other machine, ``context-setup join`` exchanges that code for this machine's token for one
provider, keeps the token in an owner-only file, points the client at the hub's remote
address with a header helper that reads that file, and checks that the hub answers as this
machine. Nothing here starts a server: the hub is the only one.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal, cast
from urllib.parse import urlsplit

import httpx
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from mcp.shared.exceptions import McpError

from context_server.client_setup import (
    ClientSetupError,
    _atomic_write,
    _check_private_file,
    _claude_config_path,
    _claude_server_entry,
    _codex_config_path,
    _configure_claude,
    _ensure_private_directory,
    _read_client_token,
    _render_codex_config,
    _validate_claude_config,
)

JoinClient = Literal["claude", "codex"]
JOIN_CLIENTS: tuple[JoinClient, ...] = ("claude", "codex")
REMOTE_HELPER = "context-remote-auth-headers"
_TIMEOUT_SECONDS = 15.0
_MAX_SERVER_FILE_BYTES = 4096

HttpClientFactory = Callable[..., httpx.AsyncClient]


def _config_dir(home: Path) -> Path:
    return home / ".config/polygentic"


def remote_token_path(home: Path, provider: str) -> Path:
    return _config_dir(home) / f"remote-token-{provider}"


def remote_server_path(home: Path) -> Path:
    return _config_dir(home) / "remote-server.json"


def hub_origin(server: str) -> str:
    """The hub's origin from what the user typed, refusing anything but a bare HTTPS origin."""
    parts = urlsplit(server.strip())
    try:
        _ = parts.port
    except ValueError as exc:
        raise ClientSetupError("The hub address has an invalid port") from exc
    if (
        parts.scheme != "https"
        or parts.hostname is None
        or parts.username is not None
        or parts.password is not None
        or parts.path not in ("", "/")
        or parts.query
        or parts.fragment
    ):
        raise ClientSetupError(
            "The hub address must look like https://hub-name.your-tailnet.ts.net"
        )
    return f"https://{parts.netloc.lower()}"


def _helper_path(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit.expanduser()
    # Console scripts sit beside the interpreter in a virtual environment: bin/ on macOS
    # and Linux, Scripts\\ with an .exe suffix on Windows.
    suffix = ".exe" if sys.platform == "win32" else ""
    return Path(sys.executable).parent / f"{REMOTE_HELPER}{suffix}"


async def _redeem(
    origin: str, code: str, http_factory: HttpClientFactory
) -> tuple[str, str, str]:
    async with http_factory(timeout=_TIMEOUT_SECONDS) as http:
        try:
            response = await http.post(f"{origin}/enroll", json={"code": code})
        except httpx.HTTPError as exc:
            raise ClientSetupError(
                f"Could not reach the hub at {origin}; check that this machine is on the "
                "private network and the hub is awake"
            ) from exc
    if response.status_code == 429:
        raise ClientSetupError(
            "The hub has closed enrollment after too many failed codes; try again later"
        )
    if response.status_code != 200:
        raise ClientSetupError(
            f"The hub refused the code (HTTP {response.status_code}); codes work once and "
            "expire, so ask for a new one with context-machine rotate"
        )
    try:
        body = response.json()
        token, machine, provider = body["token"], body["machine"], body["provider"]
    except (ValueError, KeyError, TypeError) as exc:
        raise ClientSetupError("The hub returned an unexpected enrollment reply") from exc
    if not all(isinstance(value, str) and value for value in (token, machine, provider)):
        raise ClientSetupError("The hub returned an unexpected enrollment reply")
    return token, machine, provider


async def _whoami(
    endpoint: str, token: str, http_factory: HttpClientFactory
) -> dict[str, object]:
    transport = StreamableHttpTransport(endpoint, auth=token, httpx_client_factory=http_factory)
    try:
        async with Client(transport, timeout=_TIMEOUT_SECONDS, init_timeout=_TIMEOUT_SECONDS) as c:
            result = await c.call_tool("whoami", {})
    except (httpx.HTTPError, McpError, RuntimeError, TimeoutError) as exc:
        raise ClientSetupError(f"The hub did not accept this machine's token at {endpoint}") from exc
    content = result.structured_content
    if content is None:
        raise ClientSetupError("The hub returned an invalid whoami result")
    return dict(content)


async def join(
    client: JoinClient,
    server: str,
    code: str,
    *,
    home: Path | None = None,
    codex_config: Path | None = None,
    claude_config: Path | None = None,
    claude_executable: str | None = None,
    auth_helper: Path | None = None,
    http_factory: HttpClientFactory | None = None,
) -> str:
    """Connect one client on this machine to the hub; return the machine name it joined as."""
    user_home = Path.home() if home is None else home.expanduser()
    origin = hub_origin(server)
    endpoint = f"{origin}/mcp"
    helper = _helper_path(auth_helper)
    if not helper.is_file():
        raise ClientSetupError(f"{REMOTE_HELPER} is not installed at {helper}")
    factory = http_factory or httpx.AsyncClient
    config_dir = _config_dir(user_home)
    _ensure_private_directory(config_dir)

    # Check the client's configuration before spending the one-time code.
    codex_path: Path | None = None
    codex_update: bytes | None = None
    claude_path: Path | None = None
    claude_entry: dict[str, str] | None = None
    resolved_claude: str | None = None
    if client == "codex":
        codex_path = _codex_config_path(user_home, codex_config)
        codex_update = _render_codex_config(codex_path, helper, endpoint)
    else:
        resolved_claude = claude_executable or shutil.which("claude")
        if resolved_claude is None:
            raise ClientSetupError("Claude Code CLI must be installed and available on PATH")
        claude_path = (
            claude_config.expanduser()
            if claude_config is not None
            else _claude_config_path(user_home)
        )
        claude_entry = _claude_server_entry(
            helper, endpoint, windows=sys.platform == "win32"
        )
        _validate_claude_config(claude_path, claude_entry)
    server_path = remote_server_path(user_home)
    if server_path.exists():
        recorded = read_remote_server(user_home)
        if recorded != origin:
            raise ClientSetupError(
                f"This machine already joined the hub at {recorded}; remove "
                f"{server_path} and the clients' Polygentic entries to switch hubs"
            )

    token, machine, provider = await _redeem(origin, code, factory)
    if provider != client:
        raise ClientSetupError(
            f"That code was for {provider}, not {client}; it is now used, so ask for a new "
            f"one with: context-machine rotate {machine} --provider {client}"
        )
    _atomic_write(remote_token_path(user_home, provider), f"{token}\n".encode("ascii"))
    _atomic_write(
        server_path, (json.dumps({"version": 1, "origin": origin}) + "\n").encode("utf-8")
    )

    identity = await _whoami(endpoint, token, factory)
    if identity.get("provider") != provider or identity.get("machine") != machine:
        raise ClientSetupError(
            f"The hub answered as {identity.get('provider')!r} on "
            f"{identity.get('machine')!r}, expected {provider!r} on {machine!r}"
        )

    if client == "codex":
        assert codex_path is not None
        if codex_update is not None:
            _atomic_write(codex_path, codex_update)
    else:
        assert resolved_claude is not None and claude_path is not None
        _configure_claude(resolved_claude, claude_path, helper, claude_entry)
    return machine


def read_remote_server(home: Path) -> str:
    path = remote_server_path(home)
    _check_private_file(path, max_bytes=_MAX_SERVER_FILE_BYTES)
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        origin = document["origin"]
    except (OSError, UnicodeDecodeError, ValueError, KeyError, TypeError) as exc:
        raise ClientSetupError(f"Unable to read {path}") from exc
    if document.get("version") != 1 or not isinstance(origin, str):
        raise ClientSetupError(f"Unable to read {path}")
    return hub_origin(origin)


def join_main(argv: Sequence[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="context-setup join",
        description=(
            "Connect Claude Code or Codex on this machine to a Polygentic hub on your private "
            "network, using a one-time code from context-machine on the hub."
        ),
    )
    parser.add_argument("client", choices=JOIN_CLIENTS)
    parser.add_argument(
        "--server", required=True, help="the hub's address, such as https://hub.tailnet.ts.net"
    )
    parser.add_argument("--code", required=True, help="the one-time enrollment code")
    args = parser.parse_args(argv)
    client = cast(JoinClient, args.client)
    if client == "codex" and shutil.which("codex") is None:
        parser.exit(1, "error: Codex CLI must be installed and available on PATH\n")
    try:
        machine = asyncio.run(join(client, args.server, args.code))
    except (ClientSetupError, OSError) as exc:
        parser.exit(1, f"error: {exc}\n")
    print(
        f"{client.capitalize()} on {machine} is connected to Polygentic at "
        f"{hub_origin(args.server)}."
    )


def remote_auth_headers_main() -> None:
    parser = argparse.ArgumentParser(
        description="Internal MCP helper; prints this machine's Polygentic auth header."
    )
    parser.add_argument("--provider", choices=JOIN_CLIENTS, default="codex")
    args = parser.parse_args()
    try:
        token = _read_client_token(remote_token_path(Path.home(), args.provider))
    except ClientSetupError as exc:
        parser.exit(1, f"error: {exc}\n")
    print(json.dumps({"Authorization": f"Bearer {token}"}))
