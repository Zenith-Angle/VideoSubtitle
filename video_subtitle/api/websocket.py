from __future__ import annotations

import asyncio

from fastapi import WebSocket

from video_subtitle.api.deps import get_state
from video_subtitle.api.security import authenticate_websocket
from video_subtitle.utils.log_reader import parse_log_line


async def stream_task_messages(websocket: WebSocket, task) -> None:
    if not await authenticate_websocket(websocket):
        return
    cursor = 0
    while True:
        messages = task.messages_since(cursor) if hasattr(task, "messages_since") else task.messages[cursor:]
        for message in messages:
            await websocket.send_json(message)
            cursor = int(message.get("sequence", cursor + 1))
        if task.progress.status.value in {"finished", "failed", "cancelled"} and not messages:
            break
        await asyncio.sleep(0.25)


async def stream_log_messages(websocket: WebSocket) -> None:
    if not await authenticate_websocket(websocket):
        return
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
