from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from video_subtitle.domain.enums import InputType, TaskStatus
from video_subtitle.services.task_service import ManagedTask, TaskRegistry
from video_subtitle.utils.file_utils import AUDIO_EXTENSIONS, SUBTITLE_EXTENSIONS, VIDEO_EXTENSIONS, scan_inputs, should_skip_video


@dataclass
class BatchTask:
    batch_id: str
    directory: Path
    status: TaskStatus = TaskStatus.RUNNING
    child_task_ids: list[str] = field(default_factory=list)
    total: int = 0
    completed: int = 0
    error: str | None = None


class BatchRegistry:
    def __init__(self, tasks: TaskRegistry):
        self.tasks = tasks
        self._batches: dict[str, BatchTask] = {}

    def create(self, directory: Path) -> BatchTask:
        batch = BatchTask(uuid.uuid4().hex, directory)
        self._batches[batch.batch_id] = batch

        def runner() -> None:
            try:
                inputs = [
                    path
                    for path in scan_inputs(directory)
                    if not (path.suffix.lower() in VIDEO_EXTENSIONS and should_skip_video(path))
                ]
                batch.total = len(inputs)
                for path in inputs:
                    suffix = path.suffix.lower()
                    if suffix in SUBTITLE_EXTENSIONS:
                        input_type = InputType.SUBTITLE
                    elif suffix in AUDIO_EXTENSIONS:
                        input_type = InputType.AUDIO
                    else:
                        input_type = InputType.VIDEO
                    child = self.tasks.create(path, input_type)
                    batch.child_task_ids.append(child.task_id)
                    if child.thread:
                        child.thread.join()
                    batch.completed += 1
                batch.status = TaskStatus.FINISHED
            except Exception as exc:
                batch.status = TaskStatus.FAILED
                batch.error = str(exc)

        threading.Thread(target=runner, name=f"batch-{batch.batch_id}", daemon=True).start()
        return batch

    def get(self, batch_id: str) -> BatchTask | None:
        return self._batches.get(batch_id)

    def list(self) -> list[BatchTask]:
        return list(self._batches.values())

    def pause(self, batch_id: str) -> None:
        batch = self._batches[batch_id]
        batch.status = TaskStatus.PAUSED
        for task_id in batch.child_task_ids:
            task = self.tasks.get(task_id)
            if task:
                task.pause()

    def resume(self, batch_id: str) -> None:
        batch = self._batches[batch_id]
        batch.status = TaskStatus.RUNNING
        for task_id in batch.child_task_ids:
            task = self.tasks.get(task_id)
            if task:
                task.resume()

    def cancel(self, batch_id: str) -> None:
        batch = self._batches[batch_id]
        batch.status = TaskStatus.CANCELLED
        for task_id in batch.child_task_ids:
            task = self.tasks.get(task_id)
            if task:
                task.cancel()

    def delete(self, batch_id: str) -> bool:
        batch = self._batches.pop(batch_id, None)
        if not batch:
            return False
        for task_id in batch.child_task_ids:
            self.tasks.delete(task_id)
        return True
