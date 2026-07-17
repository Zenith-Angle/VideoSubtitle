from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException

from video_subtitle.api.deps import get_state
from video_subtitle.api.schemas import BatchResponse, CreateBatchRequest

router = APIRouter()


def serialize_batch(batch) -> BatchResponse:
    return BatchResponse(
        batch_id=batch.batch_id,
        directory=str(batch.directory),
        status=batch.status.value,
        total=batch.total,
        completed=batch.completed,
        child_task_ids=batch.child_task_ids,
        error=batch.error,
        content_profile=batch.content_profile,
    )


@router.post("/batch_tasks", response_model=BatchResponse)
def create_batch(request: CreateBatchRequest) -> BatchResponse:
    directory = Path(request.directory_path)
    if not directory.exists() or not directory.is_dir():
        raise HTTPException(status_code=404, detail=f"目录不存在: {directory}")
    return serialize_batch(get_state().batches.create(directory, content_profile=request.content_profile))


@router.get("/batch_tasks/{batch_id}", response_model=BatchResponse)
def get_batch(batch_id: str) -> BatchResponse:
    batch = get_state().batches.get(batch_id)
    if not batch:
        raise HTTPException(status_code=404, detail="批量任务不存在")
    return serialize_batch(batch)


@router.delete("/batch_tasks/{batch_id}", response_model=BatchResponse)
def cancel_batch(batch_id: str) -> BatchResponse:
    state = get_state()
    if not state.batches.get(batch_id):
        raise HTTPException(status_code=404, detail="批量任务不存在")
    state.batches.cancel(batch_id)
    return serialize_batch(state.batches.get(batch_id))


@router.post("/batch_tasks/{batch_id}/pause", response_model=BatchResponse)
def pause_batch(batch_id: str) -> BatchResponse:
    state = get_state()
    if not state.batches.get(batch_id):
        raise HTTPException(status_code=404, detail="批量任务不存在")
    state.batches.pause(batch_id)
    return serialize_batch(state.batches.get(batch_id))


@router.post("/batch_tasks/{batch_id}/resume", response_model=BatchResponse)
def resume_batch(batch_id: str) -> BatchResponse:
    state = get_state()
    if not state.batches.get(batch_id):
        raise HTTPException(status_code=404, detail="批量任务不存在")
    state.batches.resume(batch_id)
    return serialize_batch(state.batches.get(batch_id))
