from __future__ import annotations

import os
import subprocess

from fastapi import APIRouter, WebSocket

from video_subtitle.api.deps import get_state
from video_subtitle.api.websocket import stream_log_messages
from video_subtitle.utils.log_reader import read_recent_logs

router = APIRouter()


@router.get("/logs/dir")
def logs_dir() -> dict:
    path = get_state().config.paths.logs_dir()
    return {"path": str(path)}


@router.get("/logs")
def list_logs() -> list[dict]:
    log_file = get_state().config.paths.logs_dir() / "backend.log"
    return read_recent_logs(log_file)


@router.delete("/logs")
def clear_logs() -> dict:
    logs_dir = get_state().config.paths.logs_dir()
    cleared: list[str] = []
    failed: list[dict[str, str]] = []
    for log_file in logs_dir.glob("*.log"):
        try:
            # 保留文件句柄和轮转结构，只截断内容，避免运行中的后端日志 handler 失效。
            log_file.write_text("", encoding="utf-8")
            cleared.append(log_file.name)
        except OSError as exc:
            failed.append({"file": log_file.name, "error": str(exc)})
    return {"cleared": cleared, "failed": failed}


@router.post("/logs/open-folder")
def open_logs_folder() -> dict:
    path = get_state().config.paths.logs_dir()
    if os.name == "nt":
        subprocess.Popen(["explorer", str(path)])
    return {"opened": True, "path": str(path)}


@router.websocket("/ws/logs")
async def logs_ws(websocket: WebSocket) -> None:
    await stream_log_messages(websocket)


@router.websocket("/logs/ws")
async def logs_ws_frontend(websocket: WebSocket) -> None:
    await stream_log_messages(websocket)
