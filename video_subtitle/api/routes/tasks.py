from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException, WebSocket

from video_subtitle.api.deps import get_state
from video_subtitle.api.schemas import CreateTaskRequest, TaskResponse
from video_subtitle.api.websocket import stream_task_messages
from video_subtitle.domain.enums import InputType
from video_subtitle.utils.file_utils import AUDIO_EXTENSIONS, SUBTITLE_EXTENSIONS, VIDEO_EXTENSIONS

router = APIRouter()


def serialize_task(task) -> TaskResponse:
    result = None
    if task.result:
        result = {
            "original_srt": str(task.result.original_srt) if task.result.original_srt else None,
            "chinese_srt": str(task.result.chinese_srt),
            "language": task.result.language,
            "segment_count": task.result.segment_count,
            "elapsed": task.result.elapsed,
        }
    return TaskResponse(
        task_id=task.task_id,
        file_path=str(task.file_path),
        input_type=task.input_type.value,
        status=task.progress.status.value,
        stage=task.progress.stage.value,
        progress=task.progress.to_message(),
        error=task.error,
        result=result,
    )


def infer_request_kind(path: Path, request: CreateTaskRequest) -> str:
    if path.is_dir():
        return "batch"

    suffix = path.suffix.lower()
    if suffix in SUBTITLE_EXTENSIONS:
        return "subtitle"
    if suffix in AUDIO_EXTENSIONS:
        return "audio"
    if suffix in VIDEO_EXTENSIONS:
        return "video"

    # 后端作为最终边界，避免前端或外部客户端把未知文件误当视频送入 ASR。
    raise HTTPException(status_code=400, detail=f"不支持的输入类型: {path.suffix or path.name}")


@router.post("/tasks", response_model=TaskResponse)
def create_task(request: CreateTaskRequest) -> TaskResponse:
    raw_path = getattr(request, "file_path", "") or getattr(request, "input_path", "")
    path = Path(raw_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"文件不存在: {path}")
    state = get_state()
    kind = infer_request_kind(path, request)
    if kind == "batch":
        if not path.is_dir():
            raise HTTPException(status_code=400, detail="批量任务需要输入目录")
        batch = state.batches.create(path)
        return TaskResponse(
            task_id=batch.batch_id,
            file_path=str(batch.directory),
            input_type="batch",
            status=batch.status.value,
            stage="batch",
            progress={
                "status": batch.status.value,
                "stage_name": "batch",
                "overall_progress": 0,
                "stage_progress": 0,
                "total_segments": batch.total,
                "translated_count": batch.completed,
            },
            error=batch.error,
            result=None,
        )
    task = state.tasks.create(
        path,
        InputType(kind),
        source_lang=request.source_lang,
        glossary=request.glossary,
        asr_preset=request.asr_preset,
        asr_engine=request.asr_engine,
        asr_model=request.asr_model,
    )
    return serialize_task(task)


@router.get("/tasks")
def list_tasks() -> list[dict]:
    state = get_state()
    records = [serialize_frontend_task(task) for task in state.tasks.list()]
    records.extend(
        {
            "id": batch.batch_id,
            "name": batch.directory.name,
            "input_path": str(batch.directory),
            "status": {"finished": "completed", "pending": "queued"}.get(batch.status.value, batch.status.value),
            "stage": "batch",
            "progress": (progress_value := int(batch.completed / batch.total * 100) if batch.total else 0),
            "overall_progress": progress_value,
            "stage_progress": progress_value,
            "total_segments": batch.total,
            "translated_count": batch.completed,
            "message": f"{batch.completed}/{batch.total}",
        }
        for batch in state.batches.list()
    )
    return records


@router.get("/tasks/{task_id}", response_model=TaskResponse)
def get_task(task_id: str) -> TaskResponse:
    task = get_state().tasks.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="任务不存在")
    return serialize_task(task)


@router.delete("/tasks/{task_id}")
def delete_task(task_id: str) -> dict:
    state = get_state()
    # 先尝试批量任务
    batch = state.batches.get(task_id)
    if batch:
        state.batches.cancel(task_id)
        state.batches.delete(task_id)
        return {"deleted": True, "task_id": task_id}

    # 再尝试单个任务
    deleted = state.tasks.delete(task_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="任务不存在")
    return {"deleted": True, "task_id": task_id}


@router.post("/tasks/{task_id}/cancel")
def cancel_task_post(task_id: str) -> dict:
    state = get_state()
    batch = state.batches.get(task_id)
    if batch:
        state.batches.cancel(task_id)
        return {
            "id": batch.batch_id,
            "name": batch.directory.name,
            "input_path": str(batch.directory),
            "status": "cancelled",
            "stage": "batch",
            "progress": int(batch.completed / batch.total * 100) if batch.total else 0,
            "message": f"{batch.completed}/{batch.total}",
        }
    task = state.tasks.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="任务不存在")
    task.cancel()
    return serialize_frontend_task(task)


@router.post("/tasks/{task_id}/pause", response_model=TaskResponse)
def pause_task(task_id: str) -> TaskResponse:
    state = get_state()
    batch = state.batches.get(task_id)
    if batch:
        state.batches.pause(task_id)
        return TaskResponse(
            task_id=batch.batch_id,
            file_path=str(batch.directory),
            input_type="batch",
            status=batch.status.value,
            stage="batch",
            progress={
                "overall_progress": int(batch.completed / batch.total * 100) if batch.total else 0,
                "stage_progress": int(batch.completed / batch.total * 100) if batch.total else 0,
                "total_segments": batch.total,
                "translated_count": batch.completed,
            },
        )
    task = state.tasks.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="任务不存在")
    task.pause()
    return serialize_task(task)


@router.post("/tasks/{task_id}/resume", response_model=TaskResponse)
def resume_task(task_id: str) -> TaskResponse:
    state = get_state()
    batch = state.batches.get(task_id)
    if batch:
        state.batches.resume(task_id)
        return TaskResponse(
            task_id=batch.batch_id,
            file_path=str(batch.directory),
            input_type="batch",
            status=batch.status.value,
            stage="batch",
            progress={
                "overall_progress": int(batch.completed / batch.total * 100) if batch.total else 0,
                "stage_progress": int(batch.completed / batch.total * 100) if batch.total else 0,
                "total_segments": batch.total,
                "translated_count": batch.completed,
            },
        )
    task = state.tasks.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="任务不存在")
    task.resume()
    return serialize_task(task)


@router.websocket("/ws/tasks/{task_id}")
async def task_ws(websocket: WebSocket, task_id: str) -> None:
    task = get_state().tasks.get(task_id)
    if not task:
        await websocket.close(code=4404)
        return
    await stream_task_messages(websocket, task)


@router.websocket("/tasks/ws")
async def all_tasks_ws(websocket: WebSocket) -> None:
    await websocket.accept()
    import asyncio

    cursors: dict[str, int] = {}
    while True:
        for task in get_state().tasks.list():
            cursor = cursors.get(task.task_id, 0)
            while cursor < len(task.messages):
                message = task.messages[cursor]
                await websocket.send_json(
                    {
                        "task_id": task.task_id,
                        "status": task.progress.status.value,
                        "stage": task.progress.stage.value,
                        "progress": task.progress.overall_progress,
                        "message": task.progress.detail,
                        "record": serialize_frontend_task(task),
                        "event": message,
                    }
                )
                cursor += 1
            cursors[task.task_id] = cursor
        await asyncio.sleep(0.5)


def serialize_frontend_task(task) -> dict:
    status_map = {"finished": "completed", "pending": "queued"}
    result_path = str(task.result.chinese_srt) if task.result else None
    return {
        "id": task.task_id,
        "name": task.file_path.name,
        "input_path": str(task.file_path),
        "status": status_map.get(task.progress.status.value, task.progress.status.value),
        "stage": task.progress.stage.value,
        "progress": task.progress.overall_progress,
        "overall_progress": task.progress.overall_progress,
        "stage_progress": task.progress.stage_progress,
        "stage_detail": task.progress.detail,
        "total_segments": task.progress.total_segments,
        "translated_count": task.progress.translated_count,
        "processed_seconds": task.progress.processed_seconds,
        "duration_seconds": task.progress.duration_seconds,
        "message": task.progress.detail or task.error,
        "output_path": result_path,
    }
