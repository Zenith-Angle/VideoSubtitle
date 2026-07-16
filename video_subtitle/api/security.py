from __future__ import annotations

import asyncio
import os
import secrets
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import Request, WebSocket
from fastapi.responses import JSONResponse


SESSION_HEADER = "X-VideoSubtitle-Token"
SESSION_FILE_ENV = "VIDEOSUBTITLE_SESSION_FILE"
SESSION_TOKEN_ENV = "VIDEOSUBTITLE_SESSION_TOKEN"

DEFAULT_ALLOWED_ORIGINS = (
    "http://127.0.0.1:5173",
    "http://localhost:5173",
    "http://tauri.localhost",
    "https://tauri.localhost",
    "tauri://localhost",
)


@dataclass(frozen=True, slots=True)
class SessionSecurity:
    token: str
    allowed_origins: tuple[str, ...] = DEFAULT_ALLOWED_ORIGINS

    def token_matches(self, candidate: str | None) -> bool:
        return bool(candidate) and secrets.compare_digest(candidate, self.token)

    def origin_allowed(self, origin: str | None, host: str | None) -> bool:
        if not origin:
            return True
        normalized = origin.rstrip("/")
        if normalized in self.allowed_origins:
            return True
        try:
            parsed = urlsplit(normalized)
        except ValueError:
            return False
        return parsed.scheme in {"http", "https"} and parsed.netloc == (host or "")


def resolve_session_token(explicit_token: str | None = None, token_file: str | Path | None = None) -> str:
    token = (explicit_token or "").strip()
    path = Path(token_file).expanduser() if token_file else None
    if not token and path and path.exists():
        token = path.read_text(encoding="utf-8").strip()
    if not token:
        token = secrets.token_urlsafe(32)
    if len(token) < 32:
        raise ValueError("VideoSubtitle session token must contain at least 32 characters")
    if path:
        _write_private_token(path, token)
    return token


def resolve_session_token_from_environment() -> str:
    return resolve_session_token(os.environ.get(SESSION_TOKEN_ENV), os.environ.get(SESSION_FILE_ENV))


def _write_private_token(path: Path, token: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(token)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
        try:
            path.chmod(0o600)
        except OSError:
            pass
    finally:
        temporary.unlink(missing_ok=True)


def is_session_bootstrap_allowed(request: Request, security: SessionSecurity) -> bool:
    origin = request.headers.get("origin")
    host = request.headers.get("host")
    fetch_site = request.headers.get("sec-fetch-site", "")
    if not security.origin_allowed(origin, host):
        return False
    if origin and origin.rstrip("/") in security.allowed_origins:
        return True
    if origin:
        return fetch_site in {"same-origin", "same-site", "none", ""}
    return request.client is not None and request.client.host in {"127.0.0.1", "::1", "testclient"}


async def require_http_session(request: Request, call_next):
    if request.method == "OPTIONS" or not request.url.path.startswith("/api/") or request.url.path in {"/api/health", "/api/session"}:
        return await call_next(request)
    security: SessionSecurity = request.app.state.session_security
    if not security.origin_allowed(request.headers.get("origin"), request.headers.get("host")):
        return JSONResponse(status_code=403, content={"detail": "Origin not allowed"})
    if not security.token_matches(request.headers.get(SESSION_HEADER)):
        return JSONResponse(status_code=401, content={"detail": "Invalid session token"})
    return await call_next(request)


async def authenticate_websocket(websocket: WebSocket) -> bool:
    security: SessionSecurity = websocket.app.state.session_security
    if not security.origin_allowed(websocket.headers.get("origin"), websocket.headers.get("host")):
        await websocket.close(code=4403)
        return False
    await websocket.accept()
    try:
        payload = await asyncio.wait_for(websocket.receive_json(), timeout=5)
    except (asyncio.TimeoutError, ValueError):
        await websocket.close(code=4401)
        return False
    if payload.get("type") != "authenticate" or not security.token_matches(payload.get("token")):
        await websocket.close(code=4401)
        return False
    await websocket.send_json({"type": "authenticated"})
    return True
