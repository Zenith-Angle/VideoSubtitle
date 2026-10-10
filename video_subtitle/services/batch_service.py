from __future__ import annotations

import copy
import inspect
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from video_subtitle.config.content_profiles import normalize_content_profile
from video_subtitle.config.workflows import DEEPSEEK_PROFILE_ID, normalize_workflow_mode
from video_subtitle.domain.enums import InputType, TaskStatus
from video_subtitle.services.task_service import TaskRegistry
from video_subtitle.utils.file_utils import AUDIO_EXTENSIONS, SUBTITLE_EXTENSIONS, VIDEO_EXTENSIONS, scan_inputs, should_skip_video


@dataclass
class BatchTask:
    batch_id: str
    directory: Path
    created_at: float = field(default_factory=time.time)
    status: TaskStatus = TaskStatus.RUNNING
    child_task_ids: list[str] = field(default_factory=list)
    total: int = 0
    completed: int = 0
    error: str | None = None
    output_dir: Path | None = None
    target_language: str = "zh"
    translation_profile: str | None = None
    fallback_chain: list[str] = field(default_factory=list)
    workflow_mode: str = "basic"
    content_profile: str = "general"
    thread: threading.Thread | None = field(default=None, repr=False)
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)
    pause_event: threading.Event = field(default_factory=threading.Event, repr=False)
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False, compare=False)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            pct = int(self.completed / self.total * 100) if self.total else 0
            status = self.status.value
            return {
                "task_id": self.batch_id,
                "id": self.batch_id,
                "created_at": self.created_at,
                "file_path": str(self.directory),
                "input_path": str(self.directory),
                "name": self.directory.name,
                "input_type": "batch",
                "status": "completed" if status == "finished" else ("queued" if status == "pending" else status),
                "stage": "batch",
                "progress": {
                    "status": status,
                    "stage_name": "batch",
                    "stage_detail": self.error or f"{self.completed}/{self.total}",
                    "overall_progress": pct,
                    "stage_progress": pct,
                    "total_segments": self.total,
                    "translated_count": self.completed,
                    "processed_seconds": None,
                    "duration_seconds": None,
                },
                "overall_progress": pct,
                "stage_progress": pct,
                "stage_detail": self.error or f"{self.completed}/{self.total}",
                "total_segments": self.total,
                "translated_count": self.completed,
                "processed_seconds": None,
                "duration_seconds": None,
                "message": self.error or f"{self.completed}/{self.total}",
                "output_path": None,
                "output_dir": str(self.output_dir) if self.output_dir else None,
                "target_language": self.target_language,
                "translation_profile": self.translation_profile,
                "fallback_chain": list(self.fallback_chain),
                "workflow_mode": self.workflow_mode,
                "content_profile": self.content_profile,
                "error": self.error,
                "result": None,
                "child_task_ids": list(self.child_task_ids),
            }


class BatchRegistry:
    def __init__(self, tasks: TaskRegistry):
        self.tasks = tasks
        self._batches: dict[str, BatchTask] = {}
        self._lock = threading.RLock()

    def create(
        self,
        directory: Path,
        *,
        output_dir: Path | str | None = None,
        target_language: str = "zh",
        translation_profile: str | None = None,
        fallback_chain: list[str] | None = None,
        glossary: dict[str, str] | None = None,
        source_lang: str | None = None,
        asr_preset: str | None = None,
        asr_engine: str | None = None,
        asr_model: str | None = None,
        workflow_mode: str | None = None,
        content_profile: str = "general",
    ) -> BatchTask:
        config = getattr(self.tasks, "config", None)
        getter = getattr(config, "get", None)
        configured = getter() if getter else {}
        configured_mode = configured.get("workflow", {}).get("mode", "basic")
        effective_mode = normalize_workflow_mode(workflow_mode, default=normalize_workflow_mode(configured_mode))
        effective_content_profile = normalize_content_profile(content_profile)
        batch = BatchTask(
            uuid.uuid4().hex,
            directory,
            output_dir=Path(output_dir) if output_dir else None,
            target_language=target_language,
            translation_profile=DEEPSEEK_PROFILE_ID,
            fallback_chain=[],
            workflow_mode=effective_mode,
            content_profile=effective_content_profile,
        )
        with self._lock:
            self._batches[batch.batch_id] = batch
        options = {
            "output_dir": batch.output_dir,
            "target_language": target_language,
            "translation_profile": translation_profile,
            "fallback_chain": list(fallback_chain or []),
            "glossary": copy.deepcopy(glossary or {}),
            "source_lang": source_lang,
            "asr_preset": asr_preset,
            "asr_engine": asr_engine,
            "asr_model": asr_model,
            "workflow_mode": effective_mode,
            "content_profile": effective_content_profile,
        }

        def runner() -> None:
            try:
                known_model_tokens = self._known_model_tokens()
                inputs = [
                    path
                    for path in scan_inputs(directory, known_model_tokens=known_model_tokens)
                    if not (
                        path.suffix.lower() in VIDEO_EXTENSIONS
                        and should_skip_video(path, known_model_tokens=known_model_tokens)
                    )
                ]
                with batch._lock:
                    batch.total = len(inputs)
                for path in inputs:
                    self._pause_gate(batch)
                    if batch.cancel_event.is_set():
                        self._set_cancelled(batch)
                        return
                    suffix = path.suffix.lower()
                    input_type = InputType.SUBTITLE if suffix in SUBTITLE_EXTENSIONS else InputType.AUDIO if suffix in AUDIO_EXTENSIONS else InputType.VIDEO
                    child = self._create_child(path, input_type, options)
                    with batch._lock:
                        batch.child_task_ids.append(child.task_id)
                    if child.thread:
                        child.thread.join()
                    self._pause_gate(batch)
                    if batch.cancel_event.is_set():
                        self._set_cancelled(batch)
                        return
                    child_status = getattr(getattr(child, "progress", None), "status", None)
                    if child_status == TaskStatus.FAILED:
                        self._set_failed(batch, getattr(child, "error", None) or f"子任务失败: {child.task_id}")
                        return
                    if child_status == TaskStatus.CANCELLED:
                        self._set_cancelled(batch)
                        return
                    if child_status == TaskStatus.NEEDS_ATTENTION:
                        # A recoverable child does not block later files or count as success.
                        continue
                    with batch._lock:
                        batch.completed += 1
                with batch._lock:
                    if batch.status not in {TaskStatus.CANCELLED, TaskStatus.FAILED}:
                        batch.status = TaskStatus.FINISHED if batch.completed == batch.total else TaskStatus.NEEDS_ATTENTION
                        if batch.status == TaskStatus.NEEDS_ATTENTION:
                            batch.error = f'{batch.completed}/{batch.total} 个文件完成，其余进度已保存，可在各文件任务中继续处理'
            except Exception as exc:
                self._set_failed(batch, str(exc))

        batch.thread = threading.Thread(target=runner, name=f"batch-{batch.batch_id}", daemon=True)
        batch.thread.start()
        return batch

    def _known_model_tokens(self) -> tuple[str, ...]:
        config = getattr(self.tasks, "config", None)
        getter = getattr(config, "get", None)
        if not getter:
            return ()
        try:
            cfg = getter() or {}
        except Exception:
            return ()
        asr = cfg.get("asr", {}) or {}
        llm = cfg.get("llm", {}) or {}
        profiles = llm.get("profiles", {}) or {}
        values: list[str] = [str(asr.get("model") or ""), str(asr.get("preset") or "")]
        values.extend(str(item) for item in llm.get("fallback_chain", []) or [])
        for profile in profiles.values():
            if isinstance(profile, dict):
                values.extend(str(profile.get(key) or "") for key in ("model_id", "model"))
        return tuple(item for item in values if item)

    def _create_child(self, path: Path, input_type: InputType, options: dict[str, Any]):
        create = self.tasks.create
        params = inspect.signature(create).parameters
        accepts_kwargs = any(parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in params.values())
        kwargs = options if accepts_kwargs else {key: value for key, value in options.items() if key in params}
        return create(path, input_type, **kwargs)

    def _pause_gate(self, batch: BatchTask) -> None:
        while batch.pause_event.is_set() and not batch.cancel_event.is_set():
            with batch._lock:
                batch.status = TaskStatus.PAUSED
            time.sleep(0.05)
        if batch.cancel_event.is_set():
            return
        with batch._lock:
            if batch.status == TaskStatus.PAUSED:
                batch.status = TaskStatus.RUNNING

    @staticmethod
    def _set_cancelled(batch: BatchTask) -> None:
        with batch._lock:
            batch.status = TaskStatus.CANCELLED

    @staticmethod
    def _set_failed(batch: BatchTask, error: str) -> None:
        with batch._lock:
            if batch.status != TaskStatus.CANCELLED:
                batch.status = TaskStatus.FAILED
                batch.error = error

    def get(self, batch_id: str) -> BatchTask | None:
        with self._lock:
            batch = self._batches.get(batch_id)
            if batch:
                self._refresh_recovered(batch)
            return batch

    def list(self) -> list[BatchTask]:
        with self._lock:
            for batch in self._batches.values():
                self._refresh_recovered(batch)
            return list(self._batches.values())

    def _refresh_recovered(self, batch: BatchTask) -> None:
        if batch.status != TaskStatus.NEEDS_ATTENTION:
            return
        with batch._lock:
            batch.completed = sum(getattr(getattr(self.tasks.get(task_id), 'progress', None), 'status', None) == TaskStatus.FINISHED
                for task_id in batch.child_task_ids)
            if batch.completed == batch.total:
                batch.status = TaskStatus.FINISHED
                batch.error = None
            else:
                batch.error = f'{batch.completed}/{batch.total} 个文件完成，其余进度已保存，可在各文件任务中继续处理'

    def pause(self, batch_id: str) -> bool:
        batch = self.get(batch_id)
        if not batch or batch.status in {TaskStatus.FINISHED, TaskStatus.FAILED, TaskStatus.CANCELLED}:
            return False
        batch.pause_event.set()
        for task_id in list(batch.child_task_ids):
            task = self.tasks.get(task_id)
            if task:
                task.pause()
        return True

    def resume(self, batch_id: str) -> bool:
        batch = self.get(batch_id)
        if not batch or batch.status in {TaskStatus.FINISHED, TaskStatus.FAILED, TaskStatus.CANCELLED}:
            return False
        batch.pause_event.clear()
        for task_id in list(batch.child_task_ids):
            task = self.tasks.get(task_id)
            if task:
                task.resume()
        return True

    def cancel(self, batch_id: str) -> bool:
        batch = self.get(batch_id)
        if not batch:
            return False
        with batch._lock:
            if batch.status in {TaskStatus.FINISHED, TaskStatus.FAILED, TaskStatus.CANCELLED}:
                return batch.status == TaskStatus.CANCELLED
            batch.cancel_event.set()
            batch.pause_event.clear()
            batch.status = TaskStatus.CANCELLED
        for task_id in list(batch.child_task_ids):
            task = self.tasks.get(task_id)
            if task:
                task.cancel()
        return True

    def delete(self, batch_id: str) -> bool:
        batch = self.get(batch_id)
        if not batch:
            return False
        self.cancel(batch_id)
        if batch.thread and batch.thread.is_alive():
            batch.thread.join(timeout=3)
            if batch.thread.is_alive():
                return False
        for task_id in list(batch.child_task_ids):
            if not self.tasks.delete(task_id):
                return False
        with self._lock:
            if self._batches.get(batch_id) is batch:
                del self._batches[batch_id]
                return True
        return False
