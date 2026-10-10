from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.staticfiles import StaticFiles

from video_subtitle import __version__
from video_subtitle.api import deps
from video_subtitle.api.routes import batch, config, health, local_files, logs, models, tasks
from video_subtitle.api.security import DEFAULT_ALLOWED_ORIGINS, SessionSecurity, is_session_bootstrap_allowed, require_http_session, resolve_session_token
from video_subtitle.config.manager import ConfigManager


def _find_frontend_dir(app_root: Path) -> Path | None:
    """在发布包或项目根目录下查找前端静态文件目录。

    优先查找 app_root 同级的 frontend/dist（开发模式），
    其次查找发布日期（embedded-python 的同级 frontend 目录）。
    """
    candidates = [
        app_root / "frontend" / "dist",
        app_root.parent / "frontend" / "dist",
        app_root.parent.parent / "frontend",
    ]
    for candidate in candidates:
        index = candidate / "index.html"
        if index.exists():
            return candidate
    return None


def create_app(
    config_manager: ConfigManager,
    *,
    session_token: str | None = None,
    allowed_origins: tuple[str, ...] = DEFAULT_ALLOWED_ORIGINS,
) -> FastAPI:
    deps.init_state(config_manager)
    app = FastAPI(title="VideoSubtitle", version=__version__)
    app.state.upload_store = deps.get_state().uploads
    app.state.uploads = app.state.upload_store
    app.state.session_security = SessionSecurity(
        token=session_token or resolve_session_token(),
        allowed_origins=allowed_origins,
    )
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=["127.0.0.1", "localhost", "[::1]", "testserver"],
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(allowed_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "X-VideoSubtitle-Token", "X-VideoSubtitle-Filename"],
        expose_headers=["Content-Disposition"],
    )
    app.middleware("http")(require_http_session)

    @app.get("/api/session", include_in_schema=False)
    def bootstrap_session(request: Request, response: Response) -> dict[str, str]:
        security: SessionSecurity = request.app.state.session_security
        if not is_session_bootstrap_allowed(request, security):
            raise HTTPException(status_code=403, detail="Session bootstrap not allowed")
        response.headers["Cache-Control"] = "no-store"
        response.headers["Pragma"] = "no-cache"
        return {"token": security.token}
    app.include_router(health.router)
    app.include_router(tasks.router, prefix="/api")
    app.include_router(local_files.router, prefix="/api")
    app.include_router(batch.router, prefix="/api")
    app.include_router(config.router, prefix="/api")
    app.include_router(models.router, prefix="/api")
    app.include_router(logs.router, prefix="/api")

    # 托管前端静态文件，用户在浏览器访问 http://127.0.0.1:18923 即可使用
    frontend_dir = _find_frontend_dir(config_manager.paths.app_root)
    if frontend_dir:
        app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")

    return app
