from __future__ import annotations

import math
import time
from collections import deque
from urllib.parse import urlsplit

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from context_server.machines import (
    ENROLL_PATH,
    LISTENER,
    LOCAL_LISTENER,
    REMOTE_LISTENER,
    Listener,
)

MAX_REQUEST_BODY_BYTES = 1024 * 1024
MAX_REQUESTS_PER_MINUTE = 600
# Remote machines share their own budget, so they cannot use up the hub's agents' budget.
MAX_REMOTE_REQUESTS_PER_MINUTE = 300
RATE_LIMIT_WINDOW_SECONDS = 60.0
_LOOPBACK_HOSTNAMES = frozenset({"localhost", "127.0.0.1", "::1"})


class RequestBoundaryMiddleware:
    """Enforce request boundaries before MCP and OAuth routes run.

    With a remote port configured, a request that arrived on that port is remote: it must
    name one of the remote hosts, carry no browser origin, and ask only for /mcp or the
    enrollment route. Which port a request arrived on comes from the listening socket
    (the ASGI ``server`` field), never from a header, so a forwarded header cannot make a
    remote request look local.
    """

    def __init__(
        self,
        app: ASGIApp,
        allowed_hosts: tuple[str, ...],
        allowed_origins: tuple[str, ...],
        remote_port: int | None = None,
        remote_allowed_hosts: tuple[str, ...] = (),
    ) -> None:
        self.app = app
        self.allowed_hosts = frozenset(host.lower().rstrip(".") for host in allowed_hosts)
        self.allowed_origins = frozenset(origin.lower() for origin in allowed_origins)
        self.remote_port = remote_port
        self.remote_allowed_hosts = frozenset(
            host.lower().rstrip(".") for host in remote_allowed_hosts
        )
        self._request_timestamps: deque[float] = deque()
        self._remote_request_timestamps: deque[float] = deque()

    def _listener(self, scope: Scope) -> Listener:
        server = scope.get("server")
        if (
            self.remote_port is not None
            and server is not None
            and len(server) == 2
            and server[1] == self.remote_port
        ):
            return REMOTE_LISTENER
        return LOCAL_LISTENER

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            if scope["type"] == "websocket" and self._listener(scope) == REMOTE_LISTENER:
                # Only HTTP is checked here, so nothing but HTTP is served remotely.
                await send({"type": "websocket.close", "code": 1008})
                return
            await self.app(scope, receive, send)
            return

        listener = self._listener(scope)
        headers = scope.get("headers", [])
        hosts = [value for name, value in headers if name.lower() == b"host"]
        origins = [value for name, value in headers if name.lower() == b"origin"]
        if len(hosts) != 1 or len(origins) > 1:
            await self._forbidden(send)
            return
        if listener == REMOTE_LISTENER and origins:
            # No browser page is served to remote machines, so no browser request is valid.
            await self._forbidden(send)
            return

        try:
            host = hosts[0].decode("ascii")
            parsed_host = urlsplit(f"//{host}")
            hostname = parsed_host.hostname
            _ = parsed_host.port
        except (UnicodeDecodeError, ValueError):
            await self._forbidden(send)
            return

        if (
            hostname is None
            or parsed_host.path
            or parsed_host.query
            or parsed_host.fragment
            or parsed_host.username is not None
            or parsed_host.password is not None
            or hostname.lower().rstrip(".")
            not in (
                self.remote_allowed_hosts if listener == REMOTE_LISTENER else self.allowed_hosts
            )
        ):
            await self._forbidden(send)
            return

        path = scope.get("path", "")
        if listener == REMOTE_LISTENER:
            if not (path == "/mcp" or path.startswith("/mcp/") or path == ENROLL_PATH):
                await self._respond(send, 404, b"Not found")
                return
        elif path == ENROLL_PATH:
            await self._respond(send, 404, b"Not found")
            return

        if origins:
            try:
                origin = origins[0].decode("ascii").lower()
                parsed_origin = urlsplit(origin)
                _ = parsed_origin.port
            except (UnicodeDecodeError, ValueError):
                await self._forbidden(send)
                return
            # The control center page posts to its own origin. Allow exactly that, and only
            # for /ui on a loopback host; every other route keeps the configured allowlist.
            control_center_same_origin = (
                scope.get("path", "").startswith("/ui/")
                and hostname.lower().rstrip(".") in _LOOPBACK_HOSTNAMES
                and origin == f"http://{host.lower()}"
            )
            if not control_center_same_origin and (
                parsed_origin.scheme not in {"http", "https"}
                or not parsed_origin.netloc
                or parsed_origin.path
                or parsed_origin.query
                or parsed_origin.fragment
                or parsed_origin.username is not None
                or parsed_origin.password is not None
                or origin not in self.allowed_origins
            ):
                await self._forbidden(send)
                return

        timestamps, limit = (
            (self._remote_request_timestamps, MAX_REMOTE_REQUESTS_PER_MINUTE)
            if listener == REMOTE_LISTENER
            else (self._request_timestamps, MAX_REQUESTS_PER_MINUTE)
        )
        if not self._allow_request(timestamps, limit):
            retry_after = max(
                1,
                math.ceil(RATE_LIMIT_WINDOW_SECONDS - (time.monotonic() - timestamps[0])),
            )
            await self._respond(
                send,
                429,
                b"Too many requests",
                [(b"retry-after", str(retry_after).encode("ascii"))],
            )
            return

        content_lengths = [value for name, value in headers if name.lower() == b"content-length"]
        if len(content_lengths) > 1:
            await self._respond(send, 400, b"Invalid Content-Length")
            return
        if content_lengths:
            try:
                content_length = int(content_lengths[0])
            except ValueError:
                await self._respond(send, 400, b"Invalid Content-Length")
                return
            if content_length < 0:
                await self._respond(send, 400, b"Invalid Content-Length")
                return
            if content_length > MAX_REQUEST_BODY_BYTES:
                await self._respond(send, 413, b"Request body too large")
                return

        body = bytearray()
        more_body = True
        while more_body:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            if message["type"] != "http.request":
                continue
            body.extend(message.get("body", b""))
            if len(body) > MAX_REQUEST_BODY_BYTES:
                await self._respond(send, 413, b"Request body too large")
                return
            more_body = message.get("more_body", False)

        body_message: Message = {
            "type": "http.request",
            "body": bytes(body),
            "more_body": False,
        }
        body_pending = True

        async def replay_receive() -> Message:
            nonlocal body_pending
            if body_pending:
                body_pending = False
                return body_message
            return await receive()

        listener_token = LISTENER.set(listener)
        try:
            await self.app(scope, replay_receive, send)
        finally:
            LISTENER.reset(listener_token)

    @staticmethod
    def _allow_request(timestamps: deque[float], limit: int) -> bool:
        now = time.monotonic()
        while timestamps and now - timestamps[0] >= RATE_LIMIT_WINDOW_SECONDS:
            timestamps.popleft()
        if len(timestamps) >= limit:
            return False
        timestamps.append(now)
        return True

    @staticmethod
    async def _forbidden(send: Send) -> None:
        await RequestBoundaryMiddleware._respond(send, 403, b"Forbidden")

    @staticmethod
    async def _respond(
        send: Send, status: int, body: bytes, extra_headers: list[tuple[bytes, bytes]] | None = None
    ) -> None:
        headers = [
            (b"content-type", b"text/plain; charset=utf-8"),
            (b"content-length", str(len(body)).encode("ascii")),
            (b"cache-control", b"no-store"),
        ]
        response_start: Message = {
            "type": "http.response.start",
            "status": status,
            "headers": headers + (extra_headers or []),
        }
        await send(response_start)
        response_body: Message = {"type": "http.response.body", "body": body}
        await send(response_body)
