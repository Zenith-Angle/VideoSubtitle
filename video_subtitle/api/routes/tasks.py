from __future__ import annotations

import inspect
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request, WebSocket
from fastapi.responses import FileResponse

from video_subtitle.api.deps import get_state
from video_subtitle.api.schemas import CreateTaskRequest, TaskResponse
from video_subtitle.api.security import authenticate_websocket
from video_subtitle.api.websocket import stream_task_messages
from video_subtitle.domain.enums import InputType
from video_subtitle.utils.file_utils import AUDIO_EXTENSIONS, SUBTITLE_EXTENSIONS, VIDEO_EXTENSIONS

router = APIRouter()


def _result_value(result, key: str):
    if result is None:
        return None
    if isinstance(result, dict):
        return result.get(key)
    return getattr(result, key, None)


def _artifact_entries(task) -> list[dict]:
    """Expose safe artifact metadata while retaining legacy result paths."""

    result = getattr(task, "result", None)
    candidates = (("original", _result_value(result, "original_srt")), ("translated", _result_value(result, "chinese_srt")))
    artifacts: list[dict] = []
    seen: set[str] = set()
    for kind, raw_path in candidates:
        if not raw_path:
            continue
        path = Path(raw_path)
        key = str(path.resolve()) if path.exists() else str(path)
        if key in seen:
            continue
        seen.add(key)
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        artifacts.append(
            {
                "kind": kind,
                "basename": path.name,
                "size": size,
                "download_url": f"/api/tasks/{task.task_id}/artifacts/{kind}",
            }
        )
    return artifacts


def _create_batch_with_options(registry, path: Path, request: CreateTaskRequest):
    options = {
        "output_dir": request.output_dir,
        "target_language": request.target_language,
        "translation_profile": request.translation_profile,
        "fallback_chain": request.fallback_chain,
        "glossary": request.glossary,
        "source_lang": request.source_lang,
        "asr_preset": request.asr_preset,
        "asr_engine": request.asr_engine,
        "asr_model": request.asr_model,
        "workflow_mode": request.workflow_mode,
        "content_profile": request.content_profile,
    }
    params = inspect.signature(registry.create).parameters
    if any(parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in params.values()):
        return registry.create(path, **options)
    accepted = {key: value for key, value in options.items() if key in params}
    return registry.create(path, **accepted)


def serialize_task(task) -> TaskResponse:
    snapshot = task.snapshot() if hasattr(task, "snapshot") else _legacy_task_snapshot(task)
    snapshot["artifacts"] = _artifact_entries(task)
    return TaskResponse.model_validate(snapshot)


def _legacy_task_snapshot(task) -> dict:
    result = None
    if task.result:
        result = {
            "original_srt": str(getattr(task.result, "original_srt", None)) if getattr(task.result, "original_srt", None) else None,
            "chinese_srt": str(getattr(task.result, "chinese_srt", None)) if getattr(task.result, "chinese_srt", None) else None,
            "language": getattr(task.result, "language", None),
            "segment_count": getattr(task.result, "segment_count", 0),
            "elapsed": getattr(task.result, "elapsed", 0),
            "warnings": list(getattr(task.result, "warnings", [])),
            "processing_summary": getattr(task.result, "processing_summary", {}),
            "selected_asr_model": getattr(task.result, "selected_asr_model", None),
            "selected_translation_model": getattr(task.result, "selected_translation_model", None),
        }
    progress = task.progress.to_message()
    return {
        "task_id": task.task_id,
        "id": task.task_id,
        "file_path": str(task.file_path),
        "input_path": str(task.file_path),
        "name": task.file_path.name,
        "input_type": task.input_type.value,
        "status": task.progress.status.value,
        "stage": task.progress.stage.value,
        "progress": progress,
        "overall_progress": progress.get("overall_progress", 0),
        "stage_progress": progress.get("stage_progress", 0),
        "stage_detail": progress.get("stage_detail", ""),
        "total_segments": progress.get("total_segments", 0),
        "translated_count": progress.get("translated_count", 0),
        "message": getattr(task.progress, "detail", "") or task.error,
        "output_path": result["chinese_srt"] if result else None,
        "error": task.error,
        "warnings": list(result.get("warnings", [])) if result else [],
        "processing_summary": result.get("processing_summary", {}) if result else {},
        "selected_asr_model": result.get("selected_asr_model") if result else None,
        "selected_translation_model": result.get("selected_translation_model") if result else None,
        "workflow_mode": getattr(task, "workflow_mode", None),
        "result": result,
        "artifacts": _artifact_entries(task),
    }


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


@router.post("/uploads")
async def create_upload(request: Request) -> dict:
    state = get_state()
    filename = request.headers.get("X-VideoSubtitle-Filename")
    content_length = request.headers.get("content-length")
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if content_type and content_type != "application/octet-stream":
        raise HTTPException(status_code=415, detail="上传必须使用 application/octet-stream")
    try:
        return await state.uploads.save_stream(filename, content_length, request.stream())
    except HTTPException:
        raise
    except Exception as exc:
        from video_subtitle.services.upload_service import UploadError

        if isinstance(exc, UploadError):
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
        # The stream may fail after a partial write. UploadStore has already
        # removed that upload directory before this response is emitted.
        raise HTTPException(status_code=400, detail="上传失败") from exc


def _create_task_with_options(registry, path: Path, input_type: InputType, request: CreateTaskRequest, *, upload_id: str | None = None, output_dir: Path | None = None):
    options = {
        "source_lang": request.source_lang,
        "glossary": request.glossary,
        "asr_preset": request.asr_preset,
        "asr_engine": request.asr_engine,
        "asr_model": request.asr_model,
        "output_dir": output_dir if output_dir is not None else request.output_dir,
        "target_language": request.target_language,
        "translation_profile": request.translation_profile,
        "fallback_chain": request.fallback_chain,
        "workflow_mode": request.workflow_mode,
        "content_profile": request.content_profile,
    }
    params = inspect.signature(registry.create).parameters
    accepts_kwargs = any(parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in params.values())
    if upload_id and (accepts_kwargs or "upload_id" in params):
        options["upload_id"] = upload_id
    accepted = options if accepts_kwargs else {key: value for key, value in options.items() if key in params}
    return registry.create(path, input_type, **accepted)


@router.post("/tasks", response_model=TaskResponse)
def create_task(request: CreateTaskRequest) -> TaskResponse:
    state = get_state()
    raw_path = getattr(request, "file_path", "") or getattr(request, "input_path", "")
    if request.upload_id and (raw_path or request.output_dir):
        raise HTTPException(status_code=400, detail="upload_id 不能与本地路径或 output_dir 同时使用")
    upload_record = None
    if request.upload_id:
        resolved = state.uploads.resolve(request.upload_id, ready_only=True)
        if not resolved:
            raise HTTPException(status_code=404, detail="上传不存在或尚未就绪")
        path, upload_record = resolved
        kind = str(upload_record.get("kind") or "")
        if kind not in {"video", "audio", "subtitle"}:
            raise HTTPException(status_code=400, detail="上传类型无效")
    else:
        if not raw_path:
            raise HTTPException(status_code=400, detail="必须提供 input_path、file_path 或 upload_id")
        path = Path(raw_path)
        if not path.exists():
            raise HTTPException(status_code=404, detail=f"文件不存在: {path}")
        kind = infer_request_kind(path, request)
    if kind == "batch":
        if not path.is_dir():
            raise HTTPException(status_code=400, detail="批量任务需要输入目录")
        batch = _create_batch_with_options(state.batches, path, request)
        return TaskResponse.model_validate(batch.snapshot() if hasattr(batch, "snapshot") else _legacy_batch_snapshot(batch))
    upload_id = request.upload_id
    managed_output = state.uploads.output_dir(upload_id) if upload_id else None
    task = None
    claimed = False
    try:
        task = _create_task_with_options(
            state.tasks,
            path,
            InputType(kind),
            request,
            upload_id=upload_id,
            output_dir=managed_output,
        )
        if upload_id:
            if not hasattr(task, "upload_id"):
                setattr(task, "upload_id", upload_id)
            registry_owns_claim = getattr(state.tasks, "upload_store", None) is state.uploads
            if not registry_owns_claim and not state.uploads.claim(upload_id, task.task_id):
                # Task creation succeeded but ownership could not be recorded;
                # stop and remove it so the upload cannot be reused ambiguously.
                state.tasks.delete(task.task_id)
                raise HTTPException(status_code=409, detail="上传已被其他任务占用")
            claimed = True
        return serialize_task(task)
    except HTTPException:
        if upload_id and task is None:
            state.uploads.delete(upload_id)
        raise
    except Exception as exc:
        if upload_id and not claimed and task is None:
            state.uploads.delete(upload_id)
        raise HTTPException(status_code=400, detail=f"创建任务失败: {exc}") from exc


@router.get("/tasks")
def list_tasks() -> list[dict]:
    state = get_state()
    records = [serialize_frontend_task(task) for task in state.tasks.list()]
    records.extend(batch.snapshot() if hasattr(batch, "snapshot") else _legacy_batch_snapshot(batch) for batch in state.batches.list())
    return records


@router.get("/tasks/{task_id}", response_model=TaskResponse)
def get_task(task_id: str) -> TaskResponse:
    state = get_state()
    task = state.tasks.get(task_id)
    if not task:
        batch = state.batches.get(task_id)
        if batch:
            return TaskResponse.model_validate(batch.snapshot())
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
        if not state.batches.delete(task_id):
            raise HTTPException(status_code=409, detail="任务线程尚未停止，稍后重试删除")
        return {"deleted": True, "task_id": task_id}

    # 再尝试单个任务
    task = state.tasks.get(task_id)
    upload_id = getattr(task, "upload_id", None) if task else None
    deleted = state.tasks.delete(task_id)
    if not deleted:
        if state.tasks.get(task_id):
            raise HTTPException(status_code=409, detail="任务线程尚未停止，稍后重试删除")
        raise HTTPException(status_code=404, detail="任务不存在")
    if deleted and upload_id:
        state.uploads.delete(str(upload_id))
    return {"deleted": True, "task_id": task_id}


@router.get("/tasks/{task_id}/artifacts/{kind}")
def download_artifact(task_id: str, kind: str):
    if kind not in {"original", "translated"}:
        raise HTTPException(status_code=404, detail="工件不存在")
    state = get_state()
    task = state.tasks.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="任务不存在")
    key = "original_srt" if kind == "original" else "chinese_srt"
    raw_path = _result_value(getattr(task, "result", None), key)
    if not raw_path:
        raise HTTPException(status_code=404, detail="工件不存在")
    path = Path(raw_path)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="工件不存在")
    upload_id = getattr(task, "upload_id", None)
    if upload_id:
        state.uploads.mark_accessed(str(upload_id))
    return FileResponse(path, filename=path.name, media_type="application/octet-stream")


@router.post("/tasks/{task_id}/cancel")
def cancel_task_post(task_id: str) -> dict:
    state = get_state()
    batch = state.batches.get(task_id)
    if batch:
        if not state.batches.cancel(task_id):
            raise HTTPException(status_code=409, detail="批量任务已结束")
        return batch.snapshot()
    task = state.tasks.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="任务不存在")
    if not task.cancel():
        raise HTTPException(status_code=409, detail="任务已结束")
    return serialize_frontend_task(task)


@router.post("/tasks/{task_id}/pause", response_model=TaskResponse)
def pause_task(task_id: str) -> TaskResponse:
    state = get_state()
    batch = state.batches.get(task_id)
    if batch:
        if not state.batches.pause(task_id):
            raise HTTPException(status_code=409, detail="批量任务已结束")
        return TaskResponse.model_validate(batch.snapshot())
    task = state.tasks.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="任务不存在")
    if not task.pause():
        raise HTTPException(status_code=409, detail="任务已结束")
    return serialize_task(task)


@router.post("/tasks/{task_id}/resume", response_model=TaskResponse)
def resume_task(task_id: str) -> TaskResponse:
    state = get_state()
    batch = state.batches.get(task_id)
    if batch:
        if not state.batches.resume(task_id):
            raise HTTPException(status_code=409, detail="批量任务已结束")
        return TaskResponse.model_validate(batch.snapshot())
    task = state.tasks.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="任务不存在")
    if not task.resume():
        raise HTTPException(status_code=409, detail="任务已结束")
    return serialize_task(task)


@router.post("/tasks/{task_id}/retry", response_model=TaskResponse)
def retry_task(task_id: str) -> TaskResponse:
    state = get_state()
    if state.batches.get(task_id):
        raise HTTPException(status_code=409, detail="批量任务暂不支持阶段重试")
    try:
        task = state.tasks.retry(task_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="任务不存在") from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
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
    if not await authenticate_websocket(websocket):
        return
    import asyncio

    cursors: dict[str, int] = {}
    while True:
        for task in get_state().tasks.list():
            cursor = cursors.get(task.task_id, 0)
            messages = task.messages_since(cursor) if hasattr(task, "messages_since") else task.messages[cursor:]
            for message in messages:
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
                cursor = int(message.get("sequence", cursor + 1))
            cursors[task.task_id] = cursor
        # Batch tasks do not have child message streams; periodically publish the
        # current snapshot so clients see scan/create/wait transitions in real time.
        for batch in get_state().batches.list():
            await websocket.send_json({"task_id": batch.batch_id, "record": batch.snapshot(), "event": {"type": "snapshot"}})
        await asyncio.sleep(0.5)


def serialize_frontend_task(task) -> dict:
    snapshot = task.snapshot() if hasattr(task, "snapshot") else _legacy_task_snapshot(task)
    snapshot["artifacts"] = _artifact_entries(task)
    return snapshot


def _legacy_batch_snapshot(batch) -> dict:
    pct = int(batch.completed / batch.total * 100) if batch.total else 0
    return {
        "task_id": batch.batch_id,
        "id": batch.batch_id,
        "file_path": str(batch.directory),
        "input_path": str(batch.directory),
        "name": batch.directory.name,
        "input_type": "batch",
        "status": {"finished": "completed", "pending": "queued"}.get(batch.status.value, batch.status.value),
        "stage": "batch",
        "progress": {"status": batch.status.value, "stage_name": "batch", "overall_progress": pct, "stage_progress": pct, "total_segments": batch.total, "translated_count": batch.completed},
        "overall_progress": pct,
        "stage_progress": pct,
        "stage_detail": batch.error or f"{batch.completed}/{batch.total}",
        "total_segments": batch.total,
        "translated_count": batch.completed,
        "message": batch.error or f"{batch.completed}/{batch.total}",
        "output_path": None,
        "error": batch.error,
        "result": None,
    }
