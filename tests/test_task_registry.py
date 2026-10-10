from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from video_subtitle.domain.enums import InputType, TaskStage, TaskStatus
from video_subtitle.domain.models import TaskResult
from video_subtitle.services.task_service import ManagedTask, TaskRegistry, TaskService
from video_subtitle.infra.errors import TranslationInterrupted
from video_subtitle.infra.errors import AgentNeedsAttention


def test_creation_time_survives_restart_and_state_changes(config_manager, tmp_path):
    registry = TaskRegistry(config_manager)
    task = registry.create(tmp_path / 'chronology.srt', InputType.SUBTITLE, _start=False)
    created_at = task.created_at
    task._set_status(TaskStatus.PAUSED, TaskStage.PENDING)
    registry._save(task)
    restored = TaskRegistry(config_manager).get(task.task_id)
    assert restored is not None
    assert restored.snapshot()['created_at'] == created_at


def test_managed_task_message_cursor_survives_history_trimming() -> None:
    task = ManagedTask("task-1", Path("demo.srt"), InputType.SUBTITLE)
    task._max_messages = 2

    task._append_message({"type": "one"})
    task._append_message({"type": "two"})
    task._append_message({"type": "three"})

    assert [message["sequence"] for message in task.messages_since(1)] == [2, 3]
    task._append_message({"type": "four"})
    assert [message["type"] for message in task.messages_since(3)] == ["four"]


def test_restart_keeps_processing_settings_while_service_credentials_can_be_repaired(config_manager, tmp_path):
    source = tmp_path / "input.srt"
    source.write_text("1\n00:00:00,000 --> 00:00:01,000\nhello\n", encoding="utf-8")
    registry = TaskRegistry(config_manager)
    task = registry.create(source, InputType.SUBTITLE, _start=False)
    registry._save(task)
    context = task.config_snapshot["translation"]["context_cues"]
    config_manager.update({"translation": {"context_cues": 12, "enabled": False}})
    restored = TaskRegistry(config_manager).get(task.task_id)
    assert restored.config_snapshot["translation"]["context_cues"] == context
    assert restored.config_snapshot["translation"]["enabled"] is True
    assert "api_key" not in json.dumps(restored.request_options)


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


def test_managed_task_stage_change_resets_stage_local_progress() -> None:
    task = ManagedTask("id", file_path=Path(__file__), input_type=InputType.VIDEO)
    task.on_progress(
        15,
        100,
        "音频准备完成",
        {"total_segments": 9, "translated_count": 4, "processed_seconds": 30, "duration_seconds": 30},
    )

    task.on_stage(TaskStage.TRANSCRIBING, "正在运行 ASR 候选 1/3")

    assert task.progress.overall_progress == 15
    assert task.progress.stage_progress == 0
    assert task.progress.processed_seconds is None
    assert task.progress.duration_seconds is None


def test_failed_task_snapshot_replaces_stale_stage_detail_with_error() -> None:
    task = ManagedTask("id", file_path=Path(__file__), input_type=InputType.VIDEO)
    task.on_stage(TaskStage.ASR_RECONCILING, "正在计算音频内容指纹")
    task.on_progress(43, 80, "正在计算音频内容指纹", {"processed_seconds": 10, "duration_seconds": 20})

    task._set_status(TaskStatus.FAILED, TaskStage.FAILED)
    task.on_error("没有健康的 ASR 轨可用于共识")
    snapshot = task.snapshot()

    assert snapshot["error"] == "没有健康的 ASR 轨可用于共识"
    assert snapshot["message"] == "没有健康的 ASR 轨可用于共识"
    assert snapshot["stage_detail"] == "没有健康的 ASR 轨可用于共识"
    assert snapshot["progress"]["stage_detail"] == "没有健康的 ASR 轨可用于共识"
    assert snapshot["stage_progress"] == 0
    assert snapshot["processed_seconds"] is None
    assert snapshot["duration_seconds"] is None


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


def test_video_task_passes_explicit_source_language_to_asr(monkeypatch, config_manager, tmp_path) -> None:
    captured: dict[str, object] = {}
    output = tmp_path / "movie.srt"

    def fake_run_video(self, video_path, glossary, callbacks):
        captured["asr"] = self.asr_config_override
        return TaskResult(None, output, "ja", 1, 0.01)

    monkeypatch.setattr("video_subtitle.services.task_service.TaskService.run_video", fake_run_video)
    source = tmp_path / "movie.mp4"
    source.write_bytes(b"video")

    task = TaskRegistry(config_manager).create(source, InputType.VIDEO, source_lang="ja")
    task.thread.join(timeout=2)

    assert captured["asr"]["language"] == "ja"
    assert captured["asr"]["preset"] == "large-v3"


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


def test_task_pause_keeps_worker_alive_until_resume(monkeypatch, config_manager, tmp_path) -> None:
    started = threading.Event()

    def fake_run_subtitle(self, subtitle_path, source_lang, glossary, callbacks):
        started.set()
        callbacks.on_stage(TaskStage.TRANSLATING, "waiting")
        while not callbacks.should_pause():
            time.sleep(0.01)
        if hasattr(callbacks, "wait_if_paused"):
            callbacks.wait_if_paused()
        return TaskResult(None, tmp_path / "done.srt", "ja", 1, 0.01)

    monkeypatch.setattr("video_subtitle.services.task_service.TaskService.run_subtitle", fake_run_subtitle)
    registry = TaskRegistry(config_manager)
    source = tmp_path / "movie_JP.srt"
    source.write_text("", encoding="utf-8")

    task = registry.create(source, InputType.SUBTITLE)
    wait_until(started.is_set)
    task.pause()
    wait_until(lambda: task.progress.status == TaskStatus.PAUSED)
    assert task.thread is not None and task.thread.is_alive()
    task.resume()
    task.thread.join(timeout=2)

    assert task.progress.status == TaskStatus.FINISHED


def test_task_snapshot_contains_effective_options_and_frontend_fields(config_manager, tmp_path) -> None:
    source = tmp_path / "movie_JP.srt"
    source.write_text("", encoding="utf-8")
    config_manager.update(
        {
            "llm": {
                "profiles": {
                    "demo": {
                        "provider": "openai-completions",
                        "base_url": "https://example.invalid/v1",
                        "model_id": "demo-model",
                        "api_key": "test-key",
                    },
                    "backup": {
                        "provider": "openai-completions",
                        "base_url": "https://backup.invalid/v1",
                        "model_id": "backup-model",
                        "api_key": "test-key",
                    },
                }
            }
        }
    )
    registry = TaskRegistry(config_manager)
    task = registry.create(
        source,
        InputType.SUBTITLE,
        source_lang="ja",
        target_language="en",
        translation_profile="demo",
        fallback_chain=["backup"],
        output_dir=tmp_path / "out",
        content_profile="jav",
    )
    task.cancel()
    if task.thread:
        task.thread.join(timeout=2)

    snapshot = task.snapshot()
    assert snapshot["task_id"] == task.task_id
    assert snapshot["target_language"] == "en"
    assert snapshot["translation_profile"] == "demo"
    assert snapshot["fallback_chain"] == ["backup"]
    assert snapshot["workflow_mode"] == "direct"
    assert snapshot["content_profile"] == "jav"
    assert task.config_snapshot["content_profile"] == "jav"
    assert snapshot["output_dir"] == str(tmp_path / "out")
    assert {"id", "input_path", "overall_progress", "status"}.issubset(snapshot)


def test_jav_japanese_uses_quality_first_asr_for_legacy_default(config_manager, tmp_path) -> None:
    config_manager.update({
        "asr": {
            "preset": "sensevoice-optimized",
            "engine": "sensevoice",
            "model": "sensevoice",
        }
    })
    task = TaskRegistry(config_manager).create(
        tmp_path / "episode.mp4",
        InputType.VIDEO,
        source_lang="ja",
        content_profile="jav",
        _start=False,
    )

    assert task.config_snapshot["asr"]["preset"] == "large-v3"
    assert task.config_snapshot["asr"]["engine"] == "faster-whisper"
    assert "Large V3" in task.request_options["asr_policy"]
    assert task.snapshot()["selected_asr_model"] == "large-v3"


def test_jav_japanese_keeps_explicit_sensevoice_override(config_manager, tmp_path) -> None:
    config_manager.update({
        "asr": {
            "preset": "sensevoice-optimized",
            "engine": "sensevoice",
            "model": "sensevoice",
        }
    })
    task = TaskRegistry(config_manager).create(
        tmp_path / "episode.mp4",
        InputType.VIDEO,
        source_lang="ja",
        content_profile="jav",
        asr_preset="sensevoice-optimized",
        _start=False,
    )

    assert task.config_snapshot["asr"]["preset"] == "sensevoice-optimized"
    assert task.request_options["asr_policy"] is None


@pytest.mark.parametrize(
    "primary,fallback,error",
    [
        ("local_ct2_nllb", [], "不支持"),
        ("deepseek_flash", ["deepseek_flash"], "重复"),
        ("deepseek_flash", ["missing"], "不存在"),
    ],
)
def test_task_override_rejects_invalid_completion_chain(
    config_manager, tmp_path, primary, fallback, error
) -> None:
    if primary == 'local_ct2_nllb':
        config_manager.upsert_profile(primary, {'provider': 'local_ct2', 'model_id': 'legacy-model'})
    source = tmp_path / "movie.srt"
    source.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match=error):
        TaskRegistry(config_manager).create(
            source,
            InputType.SUBTITLE,
            translation_profile=primary,
            fallback_chain=fallback,
        )


def test_workflow_keeps_explicit_asr_preset_and_japanese(monkeypatch, config_manager, tmp_path) -> None:
    captured: dict[str, object] = {}
    output = tmp_path / "movie.srt"

    def fake_run_video(self, video_path, glossary, callbacks):
        captured["asr"] = self.asr_config_override
        captured["config"] = self._translation_config.get()
        return TaskResult(None, output, "ja", 1, 0.01)

    monkeypatch.setattr("video_subtitle.services.task_service.TaskService.run_video", fake_run_video)
    source = tmp_path / "movie.mp4"
    source.write_bytes(b"video")

    task = TaskRegistry(config_manager).create(
        source,
        InputType.VIDEO,
        workflow_mode="basic",
        asr_preset="large-v3-turbo",
        source_lang="ja",
    )
    task.thread.join(timeout=2)

    assert captured["asr"]["preset"] == "large-v3-turbo"
    assert captured["asr"]["language"] == "ja"
    assert captured["config"]["workflow"]["mode"] == "direct"


def test_task_workflow_snapshot_does_not_change_with_global_config(config_manager, tmp_path) -> None:
    source = tmp_path / "movie_JP.srt"
    source.write_text("", encoding="utf-8")
    task = TaskRegistry(config_manager).create(source, InputType.SUBTITLE, workflow_mode="advanced")

    config_manager.update({"workflow": {"mode": "basic"}})

    assert task.config_snapshot["workflow"]["mode"] == "direct"
    task.cancel()
    if task.thread:
        task.thread.join(timeout=2)
