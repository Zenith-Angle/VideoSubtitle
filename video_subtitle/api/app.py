from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from video_subtitle.api import deps
from video_subtitle.api.routes import batch, config, health, logs, models, tasks
from video_subtitle.config.manager import ConfigManager


def _find_frontend_dir(app_root: Path) -> Path | None:
    """在发布包或项目根目录下查找前端静态文件目录。

    优先查找 app_root 同级的 frontend/dist（开发模式），
    其次查找发布日期（embedded-python 的同级 frontend 目录）。
    """
    candidates = [
        app_root.parent / "frontend" / "dist",
        app_root.parent.parent / "frontend",
    ]
    for candidate in candidates:
        index = candidate / "index.html"
        if index.exists():
            return candidate
    return None


def create_app(config_manager: ConfigManager) -> FastAPI:
    deps.init_state(config_manager)
    app = FastAPI(title="VideoSubtitle", version="0.1.2")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(health.router)
    app.include_router(tasks.router, prefix="/api")
    app.include_router(batch.router, prefix="/api")
    app.include_router(config.router, prefix="/api")
    app.include_router(models.router, prefix="/api")
    app.include_router(logs.router, prefix="/api")

    # 托管前端静态文件，用户在浏览器访问 http://127.0.0.1:18923 即可使用
    frontend_dir = _find_frontend_dir(config_manager.paths.app_root)
    if frontend_dir:
        app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")

    return app
