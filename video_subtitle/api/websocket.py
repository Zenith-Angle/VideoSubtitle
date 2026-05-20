from __future__ import annotations

import asyncio

from fastapi import WebSocket

from video_subtitle.api.deps import get_state
from video_subtitle.utils.log_reader import parse_log_line


async def stream_task_messages(websocket: WebSocket, task) -> None:
    await websocket.accept()
    cursor = 0
    while True:
        while cursor < len(task.messages):
            await websocket.send_json(task.messages[cursor])
            cursor += 1
        if task.progress.status.value in {"finished", "failed", "cancelled"} and cursor >= len(task.messages):
            break
        await asyncio.sleep(0.25)


async def stream_log_messages(websocket: WebSocket) -> None:
    await websocket.accept()
    log_file = get_state().config.paths.logs_dir() / "backend.log"
    cursor = log_file.stat().st_size if log_file.exists() else 0
    while True:
        if log_file.exists():
            size = log_file.stat().st_size
            if size < cursor:
                cursor = 0
            if size > cursor:
                with log_file.open("r", encoding="utf-8", errors="ignore") as fh:
                    fh.seek(cursor)
                    for line in fh:
                        entry = parse_log_line(line)
                        if entry:
                            await websocket.send_json({"type": "log", **entry})
                    cursor = fh.tell()
        await asyncio.sleep(1)
