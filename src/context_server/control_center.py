"""The operator's control center: a read-only live view of sessions, spaces and requests.

The operator is a principal of its own. It signs in with the operator token from the
credential file and gets a short-lived cookie; agent bearer tokens never open these routes,
and the operator token never opens /mcp. Every route answers only on a loopback host, so a
tunnel that forwards a public name to the server cannot reach it.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import ipaddress
import json
import secrets
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from importlib import resources

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from context_server.storage import MemoryDatabase

COOKIE_NAME = "polygentic_operator"
CSRF_HEADER = "x-polygentic-csrf"
SESSION_IDLE_SECONDS = 12 * 60 * 60
SESSION_MAX_SECONDS = 7 * 24 * 60 * 60
MAX_SESSIONS = 16
MAX_TOKEN_CHARACTERS = 4096
ACTIVITY_PAGE_DEFAULT = 500
ACTIVITY_PAGE_MAX = 1000
STREAM_BATCH = 200
STREAM_POLL_SECONDS = 0.5
STREAM_HEARTBEAT_SECONDS = 15.0
# A stream ends on its own after this long and the browser reconnects with Last-Event-ID,
# so a server shutdown never waits long on an open page.
STREAM_LIFETIME_SECONDS = 30.0
# Every open stream polls the shared database connection, so cap them across all pages.
MAX_STREAMS = 8
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_STATIC_FILES = {
    "ui.js": "text/javascript; charset=utf-8",
    "ui.css": "text/css; charset=utf-8",
    "login.js": "text/javascript; charset=utf-8",
}
_SECURITY_HEADERS = {
    "content-security-policy": (
        "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
        "connect-src 'self'; font-src 'self'; object-src 'none'; base-uri 'none'; "
        "form-action 'self'; frame-ancestors 'none'"
    ),
    "x-content-type-options": "nosniff",
    "x-frame-options": "DENY",
    "referrer-policy": "no-referrer",
    "cache-control": "no-store",
}


@dataclass
class _OperatorSession:
    created: float
    last_used: float
    csrf_token: str


class OperatorSessions:
    """Signed-in control center pages, keyed by the SHA-256 of their cookie value."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._sessions: dict[str, _OperatorSession] = {}

    @staticmethod
    def _key(cookie: str) -> str:
        return hashlib.sha256(cookie.encode("utf-8")).hexdigest()

    def create(self) -> tuple[str, str]:
        now = self._clock()
        self._expire(now)
        while len(self._sessions) >= MAX_SESSIONS:
            oldest = min(self._sessions, key=lambda key: self._sessions[key].last_used)
            del self._sessions[oldest]
        cookie = secrets.token_urlsafe(32)
        csrf_token = secrets.token_urlsafe(32)
        self._sessions[self._key(cookie)] = _OperatorSession(now, now, csrf_token)
        return cookie, csrf_token

    def lookup(self, cookie: str | None, *, touch: bool = True) -> _OperatorSession | None:
        if not cookie or len(cookie) > 256:
            return None
        now = self._clock()
        self._expire(now)
        session = self._sessions.get(self._key(cookie))
        if session is not None and touch:
            session.last_used = now
        return session

    def end(self, cookie: str | None) -> None:
        if cookie:
            self._sessions.pop(self._key(cookie), None)

    def _expire(self, now: float) -> None:
        stale = [
            key
            for key, session in self._sessions.items()
            if now - session.last_used > SESSION_IDLE_SECONDS
            or now - session.created > SESSION_MAX_SECONDS
        ]
        for key in stale:
            del self._sessions[key]


def _is_local(request: Request) -> bool:
    host = request.headers.get("host", "")
    hostname = host.rsplit(":", 1)[0] if not host.startswith("[") else host[1:].split("]")[0]
    if hostname.lower().rstrip(".") not in _LOOPBACK_HOSTS:
        return False
    client = request.client
    if client is None:
        return False
    try:
        return ipaddress.ip_address(client.host).is_loopback
    except ValueError:
        return False


def _with_headers(response: Response) -> Response:
    for name, value in _SECURITY_HEADERS.items():
        response.headers[name] = value
    return response


def _json(payload: object, status_code: int = 200) -> Response:
    return _with_headers(JSONResponse(payload, status_code=status_code))


def _not_found() -> Response:
    return _with_headers(Response("Not found", status_code=404, media_type="text/plain"))


def _static(name: str) -> bytes:
    return resources.files("context_server").joinpath("ui_static", name).read_bytes()


def _int_param(request: Request, name: str, minimum: int, maximum: int) -> int | None:
    raw = request.query_params.get(name)
    if raw is None:
        return None
    if not raw.isdigit() or len(raw) > 18:
        raise ValueError(f"{name} must be a whole number")
    value = int(raw)
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return value


async def activity_stream(
    database: MemoryDatabase,
    after_id: int,
    *,
    still_signed_in: Callable[[], bool],
    stopping: Callable[[], bool] = lambda: False,
    poll_seconds: float = STREAM_POLL_SECONDS,
    heartbeat_seconds: float = STREAM_HEARTBEAT_SECONDS,
    lifetime_seconds: float = STREAM_LIFETIME_SECONDS,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> AsyncIterator[str]:
    """Server-Sent Events for every activity row after after_id, in order, without gaps."""
    started = last_sent = clock()
    last_id = after_id
    yield "retry: 1000\n\n"
    while still_signed_in() and not stopping() and clock() - started < lifetime_seconds:
        rows = await asyncio.to_thread(database.activity_after, last_id, STREAM_BATCH)
        for row in rows:
            last_id = int(str(row["id"]))
            yield f"id: {last_id}\nevent: activity\ndata: {json.dumps(row)}\n\n"
        if rows:
            last_sent = clock()
            if len(rows) == STREAM_BATCH:
                continue
        elif clock() - last_sent >= heartbeat_seconds:
            last_sent = clock()
            yield ": keepalive\n\n"
        await sleep(poll_seconds)


def mount_control_center(
    app: Starlette,
    database: MemoryDatabase,
    operator_token_sha256: str | None,
    sessions: OperatorSessions | None = None,
) -> OperatorSessions:
    """Add the /ui routes to the server's Starlette app."""
    operator_sessions = sessions or OperatorSessions()
    expected_digest = bytes.fromhex(operator_token_sha256) if operator_token_sha256 else None
    open_streams = 0

    def stopping() -> bool:
        # main() sets this to the uvicorn server's exit flag, so streams end at shutdown.
        flag = getattr(app.state, "control_center_stopping", None)
        return bool(flag()) if callable(flag) else False

    def signed_in(request: Request, *, touch: bool = True) -> _OperatorSession | None:
        if expected_digest is None:
            return None
        return operator_sessions.lookup(request.cookies.get(COOKIE_NAME), touch=touch)

    def same_origin(request: Request) -> bool:
        origin = request.headers.get("origin")
        host = request.headers.get("host")
        return origin is not None and host is not None and origin.lower() == f"http://{host}".lower()

    async def page(request: Request) -> Response:
        if not _is_local(request):
            return _not_found()
        if expected_digest is None:
            name = "disabled.html"
        else:
            name = "index.html" if signed_in(request) else "login.html"
        return _with_headers(Response(_static(name), media_type="text/html; charset=utf-8"))

    async def static(request: Request) -> Response:
        name = request.path_params["name"]
        if not _is_local(request) or name not in _STATIC_FILES:
            return _not_found()
        return _with_headers(Response(_static(name), media_type=_STATIC_FILES[name]))

    async def login(request: Request) -> Response:
        if not _is_local(request):
            return _not_found()
        if expected_digest is None:
            return _json({"error": "The control center has no operator credential"}, 404)
        if not same_origin(request):
            return _json({"error": "Sign-in must come from the control center page"}, 403)
        try:
            document = json.loads(await request.body())
        except (json.JSONDecodeError, UnicodeDecodeError, RecursionError):
            return _json({"error": "Send the token as JSON"}, 400)
        token = document.get("token") if isinstance(document, dict) else None
        if not isinstance(token, str) or not token or len(token) > MAX_TOKEN_CHARACTERS:
            return _json({"error": "That is not the operator token"}, 401)
        presented = hashlib.sha256(token.strip().encode("utf-8")).digest()
        if not hmac.compare_digest(presented, expected_digest):
            return _json({"error": "That is not the operator token"}, 401)
        cookie, _csrf = operator_sessions.create()
        response = _json({"ok": True})
        response.set_cookie(
            COOKIE_NAME,
            cookie,
            max_age=SESSION_MAX_SECONDS,
            path="/ui",
            httponly=True,
            samesite="strict",
        )
        return response

    async def logout(request: Request) -> Response:
        if not _is_local(request):
            return _not_found()
        session = signed_in(request)
        if session is None:
            return _json({"error": "Not signed in"}, 401)
        presented = request.headers.get(CSRF_HEADER, "").encode("utf-8", "surrogateescape")
        expected_csrf = session.csrf_token.encode("ascii")
        if not same_origin(request) or not hmac.compare_digest(presented, expected_csrf):
            return _json({"error": "Missing or wrong CSRF token"}, 403)
        operator_sessions.end(request.cookies.get(COOKIE_NAME))
        response = _json({"ok": True})
        response.delete_cookie(COOKIE_NAME, path="/ui", httponly=True, samesite="strict")
        return response

    def guarded(
        handler: Callable[[Request, _OperatorSession], Awaitable[Response]],
        *,
        touch: bool = True,
    ) -> Callable[[Request], Awaitable[Response]]:
        # Routes a page calls on its own (the stream and its reconnect check) pass
        # touch=False, so an unattended tab still signs out after the idle limit.
        async def route(request: Request) -> Response:
            if not _is_local(request):
                return _not_found()
            session = signed_in(request, touch=touch)
            if session is None:
                return _json({"error": "Sign in to the control center"}, 401)
            try:
                return await handler(request, session)
            except ValueError as exc:
                return _json({"error": str(exc)}, 400)

        return route

    async def me(request: Request, session: _OperatorSession) -> Response:
        return _json({"role": "operator", "csrf_token": session.csrf_token})

    async def world(request: Request, session: _OperatorSession) -> Response:
        return _json(await asyncio.to_thread(database.operator_world))

    async def activity(request: Request, session: _OperatorSession) -> Response:
        limit = _int_param(request, "limit", 1, ACTIVITY_PAGE_MAX) or ACTIVITY_PAGE_DEFAULT
        after = _int_param(request, "after", 0, 2**62)
        before = _int_param(request, "before", 1, 2**62)
        if after is not None and before is not None:
            raise ValueError("Pass after or before, not both")
        if after is not None:
            rows = await asyncio.to_thread(database.activity_after, after, limit)
        else:
            if before is None:
                before = await asyncio.to_thread(database.latest_activity_id) + 1
            rows = await asyncio.to_thread(database.activity_before, before, limit)
        return _json({"rows": rows})

    async def request_detail(request: Request, session: _OperatorSession) -> Response:
        request_id = request.path_params["request_id"]
        if len(request_id) > 128:
            return _json({"error": "Request not found"}, 404)
        detail = await asyncio.to_thread(database.operator_request, request_id)
        if detail is None:
            return _json({"error": "Request not found"}, 404)
        return _json(detail)

    async def events(request: Request, session: _OperatorSession) -> Response:
        nonlocal open_streams
        if open_streams >= MAX_STREAMS:
            return _json({"error": "Too many open control center pages"}, 429)
        header = request.headers.get("last-event-id")
        after: int
        if header is not None:
            if not header.isdigit() or len(header) > 18:
                raise ValueError("Last-Event-ID must be an activity id")
            after = int(header)
        else:
            requested = _int_param(request, "after", 0, 2**62)
            if requested is None:
                after = await asyncio.to_thread(database.latest_activity_id)
            else:
                after = requested
        cookie = request.cookies.get(COOKIE_NAME)

        async def counted() -> AsyncIterator[str]:
            nonlocal open_streams
            open_streams += 1
            try:
                async for chunk in activity_stream(
                    database,
                    after,
                    still_signed_in=lambda: operator_sessions.lookup(cookie, touch=False)
                    is not None,
                    stopping=stopping,
                    poll_seconds=STREAM_POLL_SECONDS,
                    lifetime_seconds=STREAM_LIFETIME_SECONDS,
                ):
                    yield chunk
            finally:
                open_streams -= 1

        response = StreamingResponse(counted(), media_type="text/event-stream")
        response.headers["x-accel-buffering"] = "no"
        return _with_headers(response)

    app.router.routes.extend(
        [
            Route("/ui", page, methods=["GET"]),
            Route("/ui/static/{name}", static, methods=["GET"]),
            Route("/ui/login", login, methods=["POST"]),
            Route("/ui/logout", logout, methods=["POST"]),
            Route("/ui/api/me", guarded(me, touch=False), methods=["GET"]),
            Route("/ui/api/world", guarded(world), methods=["GET"]),
            Route("/ui/api/activity", guarded(activity), methods=["GET"]),
            Route("/ui/api/requests/{request_id}", guarded(request_detail), methods=["GET"]),
            Route("/ui/events", guarded(events, touch=False), methods=["GET"]),
        ]
    )
    return operator_sessions
