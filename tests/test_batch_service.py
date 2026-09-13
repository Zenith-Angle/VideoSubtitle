from __future__ import annotations

import time
from types import SimpleNamespace

from video_subtitle.domain.enums import InputType, TaskStatus
from video_subtitle.services.batch_service import BatchRegistry


def wait_until(predicate, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("等待条件超时")


class FakeTaskRegistry:
    def __init__(self) -> None:
        self.created: list[tuple[object, InputType]] = []
        self.tasks = {}

    def create(self, path, input_type):
        self.created.append((path, input_type))
        task = SimpleNamespace(
            task_id=f"task-{len(self.created)}",
            pause=lambda: setattr(task, "paused", True),
            resume=lambda: setattr(task, "resumed", True),
            cancel=lambda: setattr(task, "cancelled", True),
            thread=SimpleNamespace(join=lambda: None),
            paused=False,
            resumed=False,
            cancelled=False,
        )
        self.tasks[task.task_id] = task
        return task

    def get(self, task_id):
        return self.tasks.get(task_id)

    def delete(self, task_id):
        self.tasks.pop(task_id, None)
        return True


def test_batch_attention_continues_later_files_and_tracks_recovery(tmp_path):
    class AttentionRegistry(FakeTaskRegistry):
        def create(self, path, input_type, **kwargs):
            task = super().create(path, input_type)
            task.progress = SimpleNamespace(status=TaskStatus.NEEDS_ATTENTION if len(self.created) == 1 else TaskStatus.FINISHED)
            return task
    for name in ('a.srt', 'b.srt'):
        (tmp_path / name).write_text('', encoding='utf-8')
    tasks = AttentionRegistry()
    registry = BatchRegistry(tasks)
    batch = registry.create(tmp_path)
    batch.thread.join(2)
    assert batch.status == TaskStatus.NEEDS_ATTENTION
    assert batch.completed == 1
    assert len(tasks.created) == 2
    tasks.get(batch.child_task_ids[0]).progress.status = TaskStatus.FINISHED
    assert registry.get(batch.batch_id).status == TaskStatus.FINISHED
    assert batch.completed == 2


def test_batch_registry_scans_inputs_and_skips_videos_with_existing_subtitles(tmp_path) -> None:
    video_with_subtitle = tmp_path / "movie.mp4"
    existing_subtitle = tmp_path / "movie_JP.srt"
    standalone_subtitle = tmp_path / "standalone.srt"
    video_without_subtitle = tmp_path / "clip.mkv"
    audio = tmp_path / "voice.flac"
    note = tmp_path / "note.txt"
    for path in [video_with_subtitle, existing_subtitle, standalone_subtitle, video_without_subtitle, audio, note]:
        path.write_text("", encoding="utf-8")

    tasks = FakeTaskRegistry()
    registry = BatchRegistry(tasks)  # type: ignore[arg-type]
    batch = registry.create(tmp_path)

    wait_until(lambda: batch.status == TaskStatus.FINISHED)

    created_paths = [path.name for path, _ in tasks.created]
    assert "movie.mp4" not in created_paths
    assert created_paths == ["clip.mkv", "movie_JP.srt", "standalone.srt", "voice.flac"]
    assert tasks.created[-1][1] == InputType.AUDIO
    assert batch.completed == 4
    assert batch.total == 4


def test_batch_pause_resume_cancel_delegates_to_children(tmp_path) -> None:
    tasks = FakeTaskRegistry()
    registry = BatchRegistry(tasks)  # type: ignore[arg-type]
    child = tasks.create(tmp_path / "a.srt", InputType.SUBTITLE)
    batch = registry.create(tmp_path / "empty")
    batch.child_task_ids.append(child.task_id)

    registry.pause(batch.batch_id)
    registry.resume(batch.batch_id)
    registry.cancel(batch.batch_id)

    assert batch.status == TaskStatus.CANCELLED
    assert child.paused is True
    assert child.resumed is True
    assert child.cancelled is True


def test_batch_child_failure_marks_batch_failed_and_stops_creating(tmp_path) -> None:
    class FailingTaskRegistry(FakeTaskRegistry):
        def create(self, path, input_type, **kwargs):
            task = super().create(path, input_type)
            task.progress = SimpleNamespace(status=TaskStatus.FAILED)
            return task

    (tmp_path / "a.srt").write_text("", encoding="utf-8")
    (tmp_path / "b.srt").write_text("", encoding="utf-8")
    tasks = FailingTaskRegistry()
    registry = BatchRegistry(tasks)  # type: ignore[arg-type]
    batch = registry.create(tmp_path)

    wait_until(lambda: batch.status in {TaskStatus.FAILED, TaskStatus.FINISHED})

    assert batch.status == TaskStatus.FAILED
    assert len(tasks.created) == 1


def test_batch_cancel_does_not_create_later_children(tmp_path) -> None:
    class SlowTaskRegistry(FakeTaskRegistry):
        def create(self, path, input_type, **kwargs):
            task = super().create(path, input_type)
            task.progress = SimpleNamespace(status=TaskStatus.RUNNING)
            task.thread = SimpleNamespace(join=lambda: time.sleep(0.2), is_alive=lambda: True)
            return task

    for name in ["a.srt", "b.srt", "c.srt"]:
        (tmp_path / name).write_text("", encoding="utf-8")
    tasks = SlowTaskRegistry()
    registry = BatchRegistry(tasks)  # type: ignore[arg-type]
    batch = registry.create(tmp_path)
    wait_until(lambda: bool(tasks.created))
    registry.cancel(batch.batch_id)

    wait_until(lambda: batch.status == TaskStatus.CANCELLED)
    assert len(tasks.created) == 1


def test_batch_propagates_effective_workflow_to_children(tmp_path) -> None:
    class CapturingRegistry(FakeTaskRegistry):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(get=lambda: {"workflow": {"mode": "advanced"}})
            self.kwargs: list[dict] = []

        def create(self, path, input_type, **kwargs):
            self.kwargs.append(kwargs)
            task = super().create(path, input_type)
            task.progress = SimpleNamespace(status=TaskStatus.FINISHED)
            return task

    (tmp_path / "a.srt").write_text("", encoding="utf-8")
    tasks = CapturingRegistry()

    batch = BatchRegistry(tasks).create(tmp_path, content_profile="jav")
    wait_until(lambda: batch.status == TaskStatus.FINISHED)

    assert batch.workflow_mode == "single_track"
    assert tasks.kwargs[0]["workflow_mode"] == "single_track"
    assert batch.content_profile == "jav"
    assert batch.snapshot()["content_profile"] == "jav"
    assert tasks.kwargs[0]["content_profile"] == "jav"
