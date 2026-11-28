from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from video_subtitle.domain.enums import InputType, TaskStage, TaskStatus
from video_subtitle.domain.models import TaskResult
from video_subtitle.services.task_service import ManagedTask, TaskRegistry, TaskService
from video_subtitle.services.translation_service import TranslationInterrupted


def test_managed_task_message_cursor_survives_history_trimming() -> None:
    task = ManagedTask("task-1", Path("demo.srt"), InputType.SUBTITLE)
    task._max_messages = 2

    task._append_message({"type": "one"})
    task._append_message({"type": "two"})
    task._append_message({"type": "three"})

    assert [message["sequence"] for message in task.messages_since(1)] == [2, 3]
    task._append_message({"type": "four"})
    assert [message["type"] for message in task.messages_since(3)] == ["four"]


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


def test_task_registry_retries_same_task_from_failed_stage(monkeypatch, config_manager, tmp_path) -> None:
    output = tmp_path / "movie.srt"
    calls = {"initial": 0, "retry": 0}

    def fake_run_subtitle(self, subtitle_path, source_lang, glossary, callbacks):
        calls["initial"] += 1

        def resume(retry_callbacks):
            calls["retry"] += 1
            retry_callbacks.on_stage(TaskStage.TRANSLATING, "正在重试翻译")
            output.write_text("translated", encoding="utf-8")
            return TaskResult(None, output, "ja", 1, 0.01)

        self._set_retry_checkpoint(TaskStage.TRANSLATING, resume, remote=False)
        callbacks.on_stage(TaskStage.TRANSLATING, "首次翻译")
        raise RuntimeError("远程服务暂时不可用")

    monkeypatch.setattr("video_subtitle.services.task_service.TaskService.run_subtitle", fake_run_subtitle)
    registry = TaskRegistry(config_manager)
    source = tmp_path / "movie_JP.srt"
    source.write_text("1\n00:00:00,000 --> 00:00:01,000\nx\n", encoding="utf-8")

    task = registry.create(source, InputType.SUBTITLE, source_lang="ja")
    task.thread.join(timeout=2)

    assert task.progress.status == TaskStatus.FAILED
    assert task.failed_stage == TaskStage.TRANSLATING
    assert task.retry_stage == TaskStage.TRANSLATING
    assert task.can_retry is True

    retried = registry.retry(task.task_id)
    assert retried is task
    task.thread.join(timeout=2)

    assert task.progress.status == TaskStatus.FINISHED
    assert task.result is not None and task.result.chinese_srt == output
    assert calls == {"initial": 1, "retry": 1}
    assert task.attempt_generation == 1


def test_task_registry_rejects_retry_while_retry_attempt_is_running(monkeypatch, config_manager, tmp_path) -> None:
    entered = threading.Event()
    release = threading.Event()
    output = tmp_path / "movie.srt"

    def fake_run_subtitle(self, subtitle_path, source_lang, glossary, callbacks):
        def resume(retry_callbacks):
            entered.set()
            release.wait(timeout=2)
            return TaskResult(None, output, "ja", 1, 0.01)

        self._set_retry_checkpoint(TaskStage.TRANSLATING, resume, remote=False)
        callbacks.on_stage(TaskStage.TRANSLATING, "首次翻译")
        raise RuntimeError("失败")

    monkeypatch.setattr("video_subtitle.services.task_service.TaskService.run_subtitle", fake_run_subtitle)
    registry = TaskRegistry(config_manager)
    source = tmp_path / "movie_JP.srt"
    source.write_text("x", encoding="utf-8")
    task = registry.create(source, InputType.SUBTITLE)
    task.thread.join(timeout=2)

    registry.retry(task.task_id)
    assert entered.wait(timeout=1)
    with pytest.raises(RuntimeError, match="任务状态已改变|尚未退出"):
        registry.retry(task.task_id)
    release.set()
    task.thread.join(timeout=2)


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

    assert captured["asr"] == {"language": "ja"}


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
    assert snapshot["workflow_mode"] == "basic"
    assert snapshot["content_profile"] == "jav"
    assert task.config_snapshot["content_profile"] == "jav"
    assert snapshot["output_dir"] == str(tmp_path / "out")
    assert {"id", "input_path", "overall_progress", "status"}.issubset(snapshot)


def test_advanced_workflow_forces_two_pass_json_policy(monkeypatch, config_manager, tmp_path) -> None:
    captured: dict[str, object] = {}
    output = tmp_path / "movie.srt"

    def fake_run_subtitle(self, subtitle_path, source_lang, glossary, callbacks):
        captured["config"] = self._translation_config.get()
        captured["mode"] = self.workflow_mode
        captured["json_pipeline"] = self.json_pipeline
        return TaskResult(None, output, "ja", 1, 0.01)

    monkeypatch.setattr("video_subtitle.services.task_service.TaskService.run_subtitle", fake_run_subtitle)
    source = tmp_path / "movie_JP.srt"
    source.write_text("", encoding="utf-8")
    config_manager.update(
        {
            "llm": {
                "profiles": {
                    "custom": {
                        "provider": "openai-completions",
                        "base_url": "https://example.invalid/v1",
                        "model_id": "custom-model",
                        "api_key": "test-key",
                    },
                    "local": {
                        "provider": "openai-completions",
                        "base_url": "https://fallback.invalid/v1",
                        "model_id": "fallback-model",
                        "api_key": "test-key",
                    },
                }
            }
        }
    )

    task = TaskRegistry(config_manager).create(
        source,
        InputType.SUBTITLE,
        workflow_mode="advanced",
        translation_profile="custom",
        fallback_chain=["local"],
        content_profile="jav",
    )
    task.thread.join(timeout=2)

    cfg = captured["config"]
    assert captured["mode"] == "advanced"
    assert captured["json_pipeline"] is not None
    assert cfg["translation"]["subtitle_planning"]["enabled"] is False
    assert cfg["translation"]["subtitle_planning"]["preprocess_enabled"] is False
    assert cfg["translation"]["subtitle_planning"]["postprocess_enabled"] is False
    assert cfg["json_pipeline"]["correction_enabled"] is True
    assert cfg["json_pipeline"]["max_tokens"] == 262144
    assert len(cfg["json_pipeline"]["tracks"]) == 3
    assert cfg["llm"]["fallback_chain"] == ["custom", "local"]
    assert cfg["json_pipeline"]["profile_id"] == "custom"
    assert cfg["content_profile"] == "jav"
    assert task.content_profile == "jav"
    assert task.translation_profile == "custom"
    assert task.fallback_chain == ["local"]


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
    source = tmp_path / "movie.srt"
    source.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match=error):
        TaskRegistry(config_manager).create(
            source,
            InputType.SUBTITLE,
            translation_profile=primary,
            fallback_chain=fallback,
        )


def test_advanced_workflow_preserves_configured_user_prompts(config_manager) -> None:
    from video_subtitle.config.workflows import workflow_config_patch

    config_manager.update(
        {
            "json_pipeline": {
                "correction_prompt": "我的整片校正提示",
                "translation_prompt": "我的 JAV 翻译提示",
            }
        }
    )

    service = TaskService(config_manager, workflow_config_patch("advanced"))

    assert service.json_pipeline is not None
    assert service.json_pipeline.config.correction_prompt == "我的整片校正提示"
    assert service.json_pipeline.config.translation_prompt == "我的 JAV 翻译提示"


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
    assert captured["config"]["translation"]["segmentation_mode"] == "basic"


def test_task_workflow_snapshot_does_not_change_with_global_config(config_manager, tmp_path) -> None:
    source = tmp_path / "movie_JP.srt"
    source.write_text("", encoding="utf-8")
    task = TaskRegistry(config_manager).create(source, InputType.SUBTITLE, workflow_mode="advanced")

    config_manager.update({"workflow": {"mode": "basic"}})

    assert task.config_snapshot["workflow"]["mode"] == "advanced"
    task.cancel()
    if task.thread:
        task.thread.join(timeout=2)


def test_basic_subtitle_splits_to_json_then_uses_one_whole_completion(
    monkeypatch, config_manager, tmp_path
) -> None:
    from video_subtitle.domain.models import SubtitleSegment
    from video_subtitle.services.advanced_pipeline_service import AdvancedStageResult, document_json

    source = tmp_path / "movie_JP.srt"
    source.write_text(
        "1\n00:00:00,000 --> 00:00:16,000\n第一句很长。第二句继续。第三句结束。\n",
        encoding="utf-8",
    )
    original_text = source.read_text(encoding="utf-8")
    calls = []

    class FakePipeline:
        def translate(self, source_document, **kwargs):
            calls.append((source_document, kwargs))
            translated_document = {
                "schema_version": "advanced-subtitle-v1",
                "cues": [{"id": 1, "start_ms": 5000, "end_ms": 6500, "text": "整片译文"}],
            }
            return AdvancedStageResult(
                translated_document,
                (SubtitleSegment(1, 5.0, 6.5, "整片译文", "zh"),),
                document_json(translated_document),
                "deepseek",
                "deepseek-v4-flash",
                "stop",
            )

    def forbidden_constructor(*args, **kwargs):
        raise AssertionError("基础整片 JSON 管线不得构造旧规划或分批翻译服务")

    monkeypatch.setattr(
        "video_subtitle.services.translation_service.TranslationService.__init__",
        forbidden_constructor,
    )
    monkeypatch.setattr(
        "video_subtitle.services.subtitle_planning_service.SubtitlePlanningService.__init__",
        forbidden_constructor,
    )
    temp_parent = tmp_path / "selected-temp-location"
    service = TaskService(config_manager, {"output_dir": str(temp_parent)})
    service.json_pipeline = FakePipeline()
    result = service.run_subtitle(source, "ja", None, DummyCallbacks())

    assert source.read_text(encoding="utf-8") == original_text
    assert len(calls) == 1
    assert len(calls[0][0]["cues"]) >= 2
    assert calls[0][1]["source_stage"] == "basic"
    assert result.original_srt is not None
    assert result.original_srt.is_relative_to(temp_parent / "字幕临时文件")
    assert result.original_srt.with_suffix(".json").exists()
    translated_json = Path(result.processing_summary["json_pipeline"]["translation"]["json"])
    assert translated_json.exists()
    assert "字幕临时文件" in translated_json.parts
    assert result.chinese_srt == tmp_path / "movie.srt"
    assert not (tmp_path / ".movie.srt.videosubtitle.json").exists()
    assert not list(tmp_path.glob("movie*.json"))
    assert "整片译文" in result.chinese_srt.read_text(encoding="utf-8")
    assert result.processing_summary["json_pipeline"]["completion_requests"] == 1


def test_uploaded_subtitle_uses_managed_root_for_final_and_temp_artifacts(
    config_manager, tmp_path
) -> None:
    from video_subtitle.domain.models import SubtitleSegment
    from video_subtitle.services.advanced_pipeline_service import AdvancedStageResult, document_json

    source = tmp_path / "upload-input" / "episode_JP.srt"
    source.parent.mkdir()
    source.write_text("1\n00:00:00,000 --> 00:00:01,000\nこんにちは\n", encoding="utf-8")
    managed = tmp_path / "upload-output"

    class FakePipeline:
        def translate(self, source_document, **kwargs):
            document = {
                "schema_version": "advanced-subtitle-v1",
                "cues": [{"id": 1, "start_ms": 0, "end_ms": 1000, "text": "你好"}],
            }
            return AdvancedStageResult(
                document,
                (SubtitleSegment(1, 0, 1, "你好", "zh"),),
                document_json(document),
                "deepseek",
                "test-model",
                "stop",
            )

    service = TaskService(
        config_manager,
        {"output_dir": str(managed), "upload_id": "upload-id"},
    )
    service.json_pipeline = FakePipeline()

    result = service.run_subtitle(source, "ja", None, DummyCallbacks())

    assert result.chinese_srt == managed / "episode.srt"
    assert result.original_srt is not None
    assert result.original_srt.is_relative_to(managed / "字幕临时文件")
    assert not (source.parent / "episode.srt").exists()


def test_basic_translation_disabled_needs_no_pipeline_or_key(monkeypatch, config_manager, tmp_path) -> None:
    config_manager.update({"translation": {"enabled": False}})
    source = tmp_path / "movie_JP.srt"
    source.write_text("1\n00:00:00,000 --> 00:00:01,000\n第一句。\n", encoding="utf-8")

    def forbidden_constructor(*args, **kwargs):
        raise AssertionError("关闭翻译时不应构造远程 JSON 管线")

    monkeypatch.setattr("video_subtitle.services.task_service.JsonSubtitlePipelineService", forbidden_constructor)
    service = TaskService(config_manager)
    result = service.run_subtitle(source, "ja", None, DummyCallbacks())

    assert service.json_pipeline is None
    assert result.original_srt is not None
    assert result.original_srt.with_suffix(".json").exists()
    assert "字幕临时文件" in result.original_srt.parts
    assert result.chinese_srt == result.original_srt
    assert not (tmp_path / "movie.srt").exists()
    assert result.processing_summary["json_pipeline"]["completion_requests"] == 0


def test_basic_invalid_model_json_keeps_source_artifacts_only(config_manager, tmp_path) -> None:
    from video_subtitle.infra.completion_clients import CompletionResponse
    from video_subtitle.services.advanced_pipeline_service import AdvancedPipelineService

    class InvalidCompletion:
        name = "fake"

        def complete(self, prompt, **kwargs):
            return CompletionResponse("not json", "deepseek", "test-model", finish_reason="stop")

    source = tmp_path / "failure_JP.srt"
    source.write_text("1\n00:00:00,000 --> 00:00:01,000\nこんにちは\n", encoding="utf-8")
    service = TaskService(config_manager)
    service.json_pipeline = AdvancedPipelineService({}, None, InvalidCompletion())

    try:
        service.run_subtitle(source, "ja", None, DummyCallbacks())
    except ValueError:
        pass
    else:
        raise AssertionError("非法模型 JSON 必须使任务失败")

    assert list((tmp_path / "字幕临时文件").rglob("failure_jp*.json"))
    assert list((tmp_path / "字幕临时文件").rglob("failure_jp*.srt"))
    assert not (tmp_path / "failure.srt").exists()
    assert not (tmp_path / "failure.json").exists()


def test_run_audio_reuses_basic_whole_json_pipeline(monkeypatch, config_manager, tmp_path) -> None:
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
    service = TaskService(config_manager)
    calls = []

    class FakePipeline:
        def ensure_available(self):
            pass

        def translate(self, source_document, **kwargs):
            from video_subtitle.services.advanced_pipeline_service import AdvancedStageResult, document_json

            calls.append(source_document)
            translated_document = {
                "schema_version": "advanced-subtitle-v1",
                "cues": [{"id": 1, "start_ms": 0, "end_ms": 1000, "text": "你好"}],
            }
            return AdvancedStageResult(
                translated_document,
                (SubtitleSegment(1, 0, 1, "你好", "zh"),),
                document_json(translated_document),
                "deepseek",
                "test-model",
                "stop",
            )

    service.json_pipeline = FakePipeline()
    callbacks = DummyCallbacks()

    result = service.run_audio(source, None, callbacks)

    assert result.original_srt.name == "voice_eng.srt"
    assert "字幕临时文件" in result.original_srt.parts
    assert result.chinese_srt == tmp_path / "voice.srt"
    assert len(calls) == 1
    assert "你好" in result.chinese_srt.read_text(encoding="utf-8")
    assert not wav.exists()


def test_advanced_media_uses_only_two_whole_json_completions(monkeypatch, config_manager, tmp_path) -> None:
    from video_subtitle.config.workflows import workflow_config_patch
    from video_subtitle.domain.models import SubtitleSegment
    from video_subtitle.services.advanced_pipeline_service import (
        AdvancedInputTrack,
        AdvancedPipelineConfig,
        AdvancedStageResult,
        document_from_segments,
        document_json,
    )

    source = tmp_path / "movie.mp4"
    source.write_bytes(b"video")
    wav = tmp_path / "prepared.wav"
    wav.write_bytes(b"wav")
    observed: list[object] = []

    monkeypatch.setattr(
        "video_subtitle.services.audio_service.AudioService.extract_audio",
        lambda self, video_path, progress_callback=None, should_stop=None: wav,
    )

    document = document_from_segments([SubtitleSegment(1, 0.0, 1.0, "こんにちは", language="ja")])
    tracks = [
        AdvancedInputTrack(f"track-{i}", f"preset-{i}", "local", f"model-{i}", "ja", document)
        for i in range(1, 4)
    ]

    def fake_asr(self, audio_path, media_path, callbacks):
        observed.append(("asr", audio_path, media_path))
        self._selected_asr_identity = "advanced-json:one,two,three"
        return tracks, "ja", [
            {"track_id": track.track_id, "srt": f"{track.track_id}.srt", "json": f"{track.track_id}.json"}
            for track in tracks
        ]

    monkeypatch.setattr(
        "video_subtitle.services.task_service.TaskService._run_advanced_asr",
        fake_asr,
    )

    class FakePipeline:
        config = AdvancedPipelineConfig()

        def ensure_available(self):
            observed.append("available")

        def correct(self, received_tracks, **kwargs):
            observed.append(("correct", received_tracks, kwargs))
            corrected_document = {
                "schema_version": "advanced-subtitle-v1",
                "cues": [{"id": 1, "start_ms": 0, "end_ms": 1200, "text": "校正原文"}],
            }
            return AdvancedStageResult(
                corrected_document,
                (SubtitleSegment(1, 0, 1.2, "校正原文", "ja"),),
                document_json(corrected_document),
                "deepseek",
                "deepseek-v4-flash",
                "stop",
            )

        def translate(self, corrected_document, **kwargs):
            observed.append(("translate", corrected_document, kwargs))
            translated_document = {
                "schema_version": "advanced-subtitle-v1",
                "cues": [{"id": 1, "start_ms": 0, "end_ms": 1200, "text": "完整译文"}],
            }
            return AdvancedStageResult(
                translated_document,
                (SubtitleSegment(1, 0, 1.2, "完整译文", "zh"),),
                document_json(translated_document),
                "deepseek",
                "deepseek-v4-flash",
                "stop",
            )

    service = TaskService(config_manager, workflow_config_patch("advanced"))
    pipeline = FakePipeline()
    service.json_pipeline = pipeline
    service.advanced_pipeline = pipeline
    result = service.run_video(source, None, DummyCallbacks())

    assert [entry[0] for entry in observed if isinstance(entry, tuple)] == ["asr", "correct", "translate"]
    assert result.original_srt.name == "movie_jp.srt"
    assert "字幕临时文件" in result.original_srt.parts
    assert result.chinese_srt == tmp_path / "movie.srt"
    assert not (tmp_path / "movie_corrected.json").exists()
    assert not (tmp_path / "movie_translated_zh.json").exists()
    assert "校正原文" in result.original_srt.read_text(encoding="utf-8")
    assert "完整译文" in result.chinese_srt.read_text(encoding="utf-8")
    assert result.processing_summary["advanced_pipeline"]["completion_requests"] == 2
    assert result.selected_asr_model == "advanced-json:one,two,three"
    assert result.selected_translation_model == "deepseek-v4-flash"


def test_advanced_asr_requests_use_requested_and_auto_language(config_manager) -> None:
    from video_subtitle.config.workflows import workflow_config_patch

    patch = workflow_config_patch("advanced")
    patch["asr"] = {"preset": "sensevoice-optimized", "language": "ja"}
    service = TaskService(config_manager, patch)

    requests = service._advanced_asr_requests()

    assert [(track_id, item["preset"], item["language"]) for track_id, item in requests] == [
        ("primary", "sensevoice-optimized", "ja"),
        ("sensevoice-auto", "sensevoice-optimized", "auto"),
        ("large-v3-turbo", "large-v3-turbo", "ja"),
    ]


def test_advanced_asr_writes_each_srt_then_parses_it_once_to_json(
    monkeypatch, config_manager, tmp_path
) -> None:
    from video_subtitle.config.workflows import workflow_config_patch
    from video_subtitle.infra.models import AsrSegment, AsrTranscript

    media = tmp_path / "movie.mp4"
    media.write_bytes(b"video")
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"wav")
    service = TaskService(config_manager, workflow_config_patch("advanced"))
    calls = {"transcribe": 0, "parse": 0}

    def fake_transcribe(self, audio_path, progress_callback=None, asr_config_override=None):
        calls["transcribe"] += 1
        return AsrTranscript(
            language="ja",
            duration=1.0,
            segments=[AsrSegment(0.0, 1.0, f"候选 {calls['transcribe']}")],
            provider="fake",
            model_name="fake-model",
        )

    original_parse = service.subtitle.parse_srt

    def counted_parse(path, source_lang=None):
        calls["parse"] += 1
        return original_parse(path, source_lang)

    monkeypatch.setattr(service.asr, "transcribe_transcript", fake_transcribe.__get__(service.asr))
    monkeypatch.setattr(service.asr, "release_provider", lambda override=None: None)
    monkeypatch.setattr(service.subtitle, "parse_srt", counted_parse)

    tracks, language, artifacts = service._run_advanced_asr(audio, media, DummyCallbacks())

    assert calls == {"transcribe": 3, "parse": 3}
    assert language == "ja"
    assert len(tracks) == 3
    assert len(artifacts) == 3
    assert all(Path(item["srt"]).exists() and Path(item["json"]).exists() for item in artifacts)
