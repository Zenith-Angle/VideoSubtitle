from __future__ import annotations

from dataclasses import dataclass

from video_subtitle.config.manager import ConfigManager
from video_subtitle.services.batch_service import BatchRegistry
from video_subtitle.services.task_service import TaskRegistry
from video_subtitle.services.upload_service import UploadStore


@dataclass
class AppState:
    config: ConfigManager
    tasks: TaskRegistry
    batches: BatchRegistry
    uploads: UploadStore


state: AppState | None = None


def init_state(config: ConfigManager) -> AppState:
    global state
    upload_root = config.paths.resolve_runtime_path(None, "cache") / "uploads"
    upload_limit = config.get().get("web", {}).get("upload_max_bytes")
    uploads = UploadStore(upload_root, max_size=upload_limit)
    # The task worker may be updated independently to accept an UploadStore;
    # keep startup source-compatible with older registries.
    import inspect

    params = inspect.signature(TaskRegistry).parameters
    if "upload_store" in params:
        tasks = TaskRegistry(config, upload_store=uploads)
    else:
        tasks = TaskRegistry(config)
    live_uploads = {
        str(getattr(task, "upload_id"))
        for task in tasks.list()
        if getattr(task, "upload_id", None)
    }
    uploads.cleanup(live_uploads)
    state = AppState(config=config, tasks=tasks, batches=BatchRegistry(tasks), uploads=uploads)
    return state


def get_state() -> AppState:
    if state is None:
        raise RuntimeError("应用状态尚未初始化")
    return state
