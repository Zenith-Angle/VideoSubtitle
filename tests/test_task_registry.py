from __future__ import annotations

import time

from video_subtitle.domain.enums import InputType, TaskStage, TaskStatus
from video_subtitle.domain.models import TaskResult
from video_subtitle.services.task_service import ManagedTask, TaskRegistry, TaskService
from video_subtitle.services.translation_service import TranslationInterrupted


def wait_until(predicate, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("等待条件超时")


class DummyCallbacks:
    def __init__(self) -> None:
        self.stages = []
        self.progress = []

    def on_stage(self, stage, detail="") -> None:
        self.stages.append((stage, detail))

    def on_progress(self, overall, stage_pct, detail, extra=None) -> None:
        self.progress.append((overall, stage_pct, detail, extra or {}))

    def on_error(self, message) -> None:
        pass

    def should_stop(self) -> bool:
        return False

    def should_pause(self) -> bool:
        return False

    def on_batch_complete(self, result_map) -> None:
        pass


def test_managed_task_progress_is_clamped() -> None:
    task = ManagedTask("id", file_path=__file__, input_type=InputType.SUBTITLE)  # type: ignore[arg-type]

    task.on_progress(
        150,
        -10,
        "detail",
        {"total_segments": 2, "translated_count": 1, "processed_seconds": 12.5, "duration_seconds": 30},
    )

    assert task.progress.overall_progress == 100
    assert task.progress.stage_progress == 0
    assert task.progress.total_segments == 2
    assert task.progress.processed_seconds == 12.5
    assert task.progress.duration_seconds == 30.0
    assert task.messages[-1]["type"] == "progress"


def test_task_registry_marks_finished(monkeypatch, config_manager, tmp_path) -> None:
    output = tmp_path / "movie.srt"

    def fake_run_subtitle(self, subtitle_path, source_lang, glossary, callbacks):
        callbacks.on_stage(TaskStage.TRANSLATING, "fake")
        return TaskResult(None, output, "ja", 1, 0.01)

    monkeypatch.setattr("video_subtitle.services.task_service.TaskService.run_subtitle", fake_run_subtitle)
    registry = TaskRegistry(config_manager)
    source = tmp_path / "movie_JP.srt"
    source.write_text("1\n00:00:00,000 --> 00:00:01,000\nx\n", encoding="utf-8")

    task = registry.create(source, InputType.SUBTITLE, source_lang="ja")
    task.thread.join(timeout=2)

    assert task.progress.status == TaskStatus.FINISHED
    assert task.result is not None
    assert task.messages[-1]["type"] == "finished"


def test_task_registry_preserves_pause_state_on_interruption(monkeypatch, config_manager, tmp_path) -> None:
    def fake_run_subtitle(self, subtitle_path, source_lang, glossary, callbacks):
        callbacks.pause()
        raise TranslationInterrupted("paused")

    monkeypatch.setattr("video_subtitle.services.task_service.TaskService.run_subtitle", fake_run_subtitle)
    registry = TaskRegistry(config_manager)
    source = tmp_path / "movie_JP.srt"
    source.write_text("", encoding="utf-8")

    task = registry.create(source, InputType.SUBTITLE)
    task.thread.join(timeout=2)

    assert task.progress.status == TaskStatus.PAUSED
    assert task.progress.stage == TaskStage.PAUSED


def test_task_registry_delete_cancels_running_task(monkeypatch, config_manager, tmp_path) -> None:
    def fake_run_subtitle(self, subtitle_path, source_lang, glossary, callbacks):
        while not callbacks.should_stop():
            time.sleep(0.01)
        raise TranslationInterrupted("cancelled")

    monkeypatch.setattr("video_subtitle.services.task_service.TaskService.run_subtitle", fake_run_subtitle)
    registry = TaskRegistry(config_manager)
    source = tmp_path / "movie_JP.srt"
    source.write_text("", encoding="utf-8")

    task = registry.create(source, InputType.SUBTITLE)
    wait_until(lambda: task.thread is not None and task.thread.is_alive())

    assert registry.delete(task.task_id) is True
    assert registry.get(task.task_id) is None


def test_run_subtitle_writes_cleaned_sidecar_before_translation(monkeypatch, config_manager, tmp_path) -> None:
    source = tmp_path / "movie_JP.srt"
    source.write_text(
        "1\n00:00:00,000 --> 00:00:16,000\n第一句很长。第二句继续。第三句结束。\n",
        encoding="utf-8",
    )
    original_text = source.read_text(encoding="utf-8")

    captured = {}

    def fake_translate(self, source_path, segments, source_lang, glossary, callbacks):
        captured["source_path"] = source_path
        captured["count"] = len(segments)
        captured["durations"] = [segment.end - segment.start for segment in segments]
        return {segment.index: f"译文{segment.index}" for segment in segments}

    monkeypatch.setattr("video_subtitle.services.translation_service.TranslationService.translate", fake_translate)
    service = TaskService(config_manager)
    callbacks = DummyCallbacks()

    result = service.run_subtitle(source, "ja", None, callbacks)

    cleaned = tmp_path / "movie_JP.cleaned.srt"
    assert source.read_text(encoding="utf-8") == original_text
    assert cleaned.exists()
    assert result.original_srt == cleaned
    assert result.chinese_srt == tmp_path / "movie.srt"
    assert captured["source_path"] == source
    assert captured["count"] == 3
    assert all(duration <= 7.0 for duration in captured["durations"])
    assert "译文1" in result.chinese_srt.read_text(encoding="utf-8")


def test_run_subtitle_skips_translation_when_disabled(monkeypatch, config_manager, tmp_path) -> None:
    config_manager.update({"translation": {"enabled": False}})
    source = tmp_path / "movie_JP.srt"
    source.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\n第一句。\n",
        encoding="utf-8",
    )

    def fail_translate(*args, **kwargs):
        raise AssertionError("关闭翻译时不应调用翻译服务")

    monkeypatch.setattr("video_subtitle.services.translation_service.TranslationService.translate", fail_translate)
    service = TaskService(config_manager)
    callbacks = DummyCallbacks()

    result = service.run_subtitle(source, "ja", None, callbacks)

    cleaned = tmp_path / "movie_JP.cleaned.srt"
    assert result.original_srt == cleaned
    assert result.chinese_srt == cleaned
    assert cleaned.exists()
    assert not (tmp_path / "movie.srt").exists()
    assert callbacks.stages[-1] == (TaskStage.FINISHED, "任务完成，已跳过翻译")
    assert callbacks.progress[-1][3]["translated_count"] == 0


def test_run_audio_reuses_media_pipeline_and_writes_audio_srt(monkeypatch, config_manager, tmp_path) -> None:
    source = tmp_path / "voice.mp3"
    source.write_bytes(b"demo")
    wav = tmp_path / "prepared.wav"
    wav.write_bytes(b"wav")

    from video_subtitle.domain.models import SubtitleSegment

    monkeypatch.setattr(
        "video_subtitle.services.audio_service.AudioService.prepare_audio",
        lambda self, audio_path, progress_callback=None: wav,
    )
    monkeypatch.setattr(
        "video_subtitle.services.asr_service.ASRService.transcribe",
        lambda self, audio_path, progress_callback=None, asr_config_override=None: [
            SubtitleSegment(1, 0.0, 1.0, "hello", language="en")
        ],
    )
    monkeypatch.setattr(
        "video_subtitle.services.translation_service.TranslationService.translate",
        lambda self, source_path, segments, source_lang, glossary, callbacks: {1: "你好"},
    )

    service = TaskService(config_manager)
    callbacks = DummyCallbacks()

    result = service.run_audio(source, None, callbacks)

    assert result.original_srt == tmp_path / "voice_eng.srt"
    assert result.chinese_srt == tmp_path / "voice.srt"
    assert "你好" in result.chinese_srt.read_text(encoding="utf-8")
    assert not wav.exists()
