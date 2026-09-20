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
from video_subtitle.infra.errors import AgentNeedsAttention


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
    assert snapshot["workflow_mode"] == "single_track"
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
    assert captured["mode"] == "single_track"
    assert captured["json_pipeline"] is not None
    assert cfg["translation"]["subtitle_planning"]["enabled"] is False
    assert cfg["translation"]["subtitle_planning"]["preprocess_enabled"] is False
    assert cfg["translation"]["subtitle_planning"]["postprocess_enabled"] is False
    assert cfg["json_pipeline"]["correction_enabled"] is False
    assert cfg["json_pipeline"]["max_tokens"] == 262144
    assert "tracks" not in cfg["json_pipeline"]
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

    assert task.config_snapshot["workflow"]["mode"] == "single_track"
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
        def correct(self, source_document, **kwargs):
            from video_subtitle.services.advanced_pipeline_service import AdvancedStageResult, document_json, parse_document
            document, segments = parse_document(source_document, language=kwargs["language"])
            return AdvancedStageResult(document, segments, document_json(document), "test", "test-model", "stop")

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
    assert calls[0][1]["source_stage"] == "source"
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
        def correct(self, source_document, **kwargs):
            from video_subtitle.services.advanced_pipeline_service import AdvancedStageResult, document_json, parse_document
            document, segments = parse_document(source_document, language=kwargs["language"])
            return AdvancedStageResult(document, segments, document_json(document), "test", "test-model", "stop")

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
    except AgentNeedsAttention:
        pass
    else:
        raise AssertionError("非法模型 JSON 必须保存现场并等待修复")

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
        def correct(self, source_document, **kwargs):
            from video_subtitle.services.advanced_pipeline_service import AdvancedStageResult, document_json, parse_document
            document, segments = parse_document(source_document, language=kwargs["language"])
            return AdvancedStageResult(document, segments, document_json(document), "test", "test-model", "stop")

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
