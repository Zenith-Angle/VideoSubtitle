from __future__ import annotations

import json
import threading
import time
from pathlib import Path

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
    assert snapshot["translation_profile"] == "deepseek_flash"
    assert snapshot["fallback_chain"] == []
    assert snapshot["workflow_mode"] == "basic"
    assert snapshot["content_profile"] == "jav"
    assert task.config_snapshot["content_profile"] == "jav"
    assert snapshot["output_dir"] == str(tmp_path / "out")
    assert {"id", "input_path", "overall_progress", "status"}.issubset(snapshot)


def test_advanced_workflow_forces_frozen_translation_policy(monkeypatch, config_manager, tmp_path) -> None:
    captured: dict[str, object] = {}
    output = tmp_path / "movie.srt"

    def fake_run_subtitle(self, subtitle_path, source_lang, glossary, callbacks):
        captured["config"] = self._translation_config.get()
        captured["mode"] = self.workflow_mode
        return TaskResult(None, output, "ja", 1, 0.01)

    monkeypatch.setattr("video_subtitle.services.task_service.TaskService.run_subtitle", fake_run_subtitle)
    source = tmp_path / "movie_JP.srt"
    source.write_text("", encoding="utf-8")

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
    assert cfg["translation"]["style"] == "faithful"
    assert cfg["translation"]["batch_size"] == 24
    assert cfg["translation"]["context_strategy"] == "off"
    assert cfg["translation"]["subtitle_planning"]["enabled"] is True
    assert cfg["translation"]["subtitle_planning"]["preprocess_enabled"] is True
    assert cfg["translation"]["subtitle_planning"]["postprocess_enabled"] is False
    assert cfg["asr_consensus"]["enabled"] is True
    assert cfg["llm"]["fallback_chain"] == ["deepseek_flash"]
    assert cfg["llm"]["profiles"]["deepseek_flash"]["thinking"] == "enabled"
    assert cfg["llm"]["profiles"]["deepseek_flash"]["reasoning_effort"] == "max"
    assert cfg["content_profile"] == "jav"
    assert task.content_profile == "jav"
    assert task.translation_profile == "deepseek_flash"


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


def test_run_subtitle_writes_cleaned_sidecar_before_translation(monkeypatch, config_manager, tmp_path) -> None:
    source = tmp_path / "movie_JP.srt"
    source.write_text(
        "1\n00:00:00,000 --> 00:00:16,000\n第一句很长。第二句继续。第三句结束。\n",
        encoding="utf-8",
    )
    original_text = source.read_text(encoding="utf-8")

    captured = {}

    def fake_translate(self, source_path, segments, source_lang, glossary, callbacks):
        self.selected_model = "actual-provider-model"
        captured["source_path"] = source_path
        captured["count"] = len(segments)
        captured["durations"] = [segment.end - segment.start for segment in segments]
        return {segment.index: f"译文{segment.index}" for segment in segments}

    monkeypatch.setattr("video_subtitle.services.translation_service.TranslationService.translate", fake_translate)
    service = TaskService(config_manager)
    callbacks = DummyCallbacks()

    result = service.run_subtitle(source, "ja", None, callbacks)

    assert source.read_text(encoding="utf-8") == original_text
    assert result.original_srt is not None
    assert result.original_srt.exists()
    assert result.original_srt != source
    assert result.original_srt.name.startswith("movie_jp_deepseek-v4-flash")
    assert result.chinese_srt == tmp_path / "movie.srt"
    assert captured["source_path"] == source
    assert captured["count"] == 3
    assert all(duration <= 7.0 for duration in captured["durations"])
    assert "译文1" in result.chinese_srt.read_text(encoding="utf-8")
    assert result.selected_translation_model == "actual-provider-model"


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

    assert result.original_srt is not None
    assert result.original_srt != source
    assert result.original_srt.name.startswith("movie_jp_deepseek-v4-flash")
    assert result.chinese_srt == result.original_srt
    assert result.original_srt.exists()
    assert not (tmp_path / "movie.srt").exists()
    assert callbacks.stages[-1] == (TaskStage.FINISHED, "任务完成，已跳过翻译")
    assert callbacks.progress[-1][3]["translated_count"] == 0


def test_run_subtitle_honors_output_dir_without_overwriting_source(monkeypatch, config_manager, tmp_path) -> None:
    source = tmp_path / "movie.srt"
    source.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\nhello\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / "outputs"
    monkeypatch.setattr(
        "video_subtitle.services.translation_service.TranslationService.translate",
        lambda self, source_path, segments, source_lang, glossary, callbacks: {1: "你好"},
    )
    result = TaskService(config_manager, {"output_dir": str(output_dir)}).run_subtitle(
        source,
        "en",
        None,
        DummyCallbacks(),
    )

    assert source.read_text(encoding="utf-8").endswith("hello\n")
    assert result.original_srt == output_dir / "movie_eng.srt"
    assert result.chinese_srt.parent == output_dir
    assert result.chinese_srt != source
    assert result.chinese_srt.exists()


def test_run_subtitle_applies_pre_and_post_llm_planning(monkeypatch, config_manager, tmp_path) -> None:
    from video_subtitle.domain.models import SubtitleSegment
    from video_subtitle.services.subtitle_planning_service import SubtitlePlanningResult

    config_manager.update(
        {
            "translation": {
                "subtitle_planning": {
                    "enabled": True,
                    "preprocess_enabled": True,
                    "postprocess_enabled": True,
                }
            }
        }
    )

    source = tmp_path / "planned_JP.srt"
    source.write_text(
        "1\n00:00:00,000 --> 00:00:05,000\nこん\n\n"
        "2\n00:00:05,020 --> 00:00:10,000\nにち\n\n"
        "3\n00:00:10,020 --> 00:00:15,000\nはー\n",
        encoding="utf-8",
    )
    stages: list[str] = []
    translated_source: list[str] = []

    def fake_plan(
        self,
        stage,
        segments,
        callbacks=None,
        check_interrupt=None,
        progress_callback=None,
    ):
        stages.append(stage)
        if stage == "pre":
            planned = [SubtitleSegment(1, 0.0, 2.0, "こんにちはー", "ja", source_ids=(1, 2, 3))]
        else:
            planned = [SubtitleSegment(1, 0.0, 2.0, segments[0].text, "ja", "你好啊。", (1, 2, 3))]
        return SubtitlePlanningResult(
            planned,
            [f"{stage}-warning"],
            {"provider": "fake", "accepted": 1, "fallback_windows": 0},
        )

    def fake_translate(self, source_path, segments, source_lang, glossary, callbacks):
        translated_source.extend(item.text for item in segments)
        return {item.index: "你好啊" for item in segments}

    monkeypatch.setattr(
        "video_subtitle.services.subtitle_planning_service.SubtitlePlanningService.plan",
        fake_plan,
    )
    monkeypatch.setattr(
        "video_subtitle.services.translation_service.TranslationService.translate",
        fake_translate,
    )

    result = TaskService(config_manager).run_subtitle(source, "ja", None, DummyCallbacks())

    assert stages == ["pre", "post"]
    assert translated_source == ["こんにちはー"]
    assert "你好啊。" in result.chinese_srt.read_text(encoding="utf-8")
    assert result.warnings == ["pre-warning", "post-warning"]
    assert result.processing_summary["subtitle_planning"]["pre"]["accepted"] == 1
    assert result.processing_summary["subtitle_planning"]["post"]["accepted"] == 1


def test_run_subtitle_uses_real_planner_contract_with_fake_completion(monkeypatch, config_manager, tmp_path) -> None:
    from video_subtitle.infra.completion_clients import CompletionResponse

    config_manager.update(
        {
            "translation": {
                "subtitle_planning": {
                    "enabled": True,
                    "preprocess_enabled": True,
                    "postprocess_enabled": True,
                }
            }
        }
    )

    source = tmp_path / "real-planner_JP.srt"
    source.write_text(
        "1\n00:00:00,000 --> 00:00:05,000\nこん\n\n"
        "2\n00:00:05,020 --> 00:00:10,000\nにち\n\n"
        "3\n00:00:10,020 --> 00:00:15,000\nはー\n",
        encoding="utf-8",
    )

    class CompletionSequence:
        name = "fake"

        def __init__(self) -> None:
            self.payloads = iter([
                {"source_ids": [1, 2, 3], "layout_op": "merge", "original_text": "こん\nにち\nはー", "edits": [], "output_parts": ["こんにちはー"]},
                {"source_ids": [1, 2, 3], "layout_op": "keep", "original_text": "你好あ", "edits": [{"kind": "repair", "start": 2, "end": 3, "replacement": "啊", "confidence": 0.99, "evidence_scope": "predictive", "evidence_source_ids": []}], "output_parts": ["你好啊"]},
            ])

        def complete(self, prompt, **kwargs):
            return CompletionResponse(json.dumps(next(self.payloads), ensure_ascii=False), "fake", "test-model")

    completion = CompletionSequence()
    monkeypatch.setattr(
        "video_subtitle.services.subtitle_planning_service.build_completion_client",
        lambda config, warnings: completion,
    )
    monkeypatch.setattr(
        "video_subtitle.services.translation_service.TranslationService.translate",
        lambda self, source_path, segments, source_lang, glossary, callbacks: {item.index: "你好あ" for item in segments},
    )

    result = TaskService(config_manager).run_subtitle(source, "ja", None, DummyCallbacks())

    assert "你好啊" in result.chinese_srt.read_text(encoding="utf-8")
    assert result.processing_summary["subtitle_planning"]["pre"]["accepted"] == 1
    assert result.processing_summary["subtitle_planning"]["post"]["accepted"] == 1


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


def test_advanced_media_uses_consensus_before_translation(monkeypatch, config_manager, tmp_path) -> None:
    from video_subtitle.config.workflows import workflow_config_patch
    from video_subtitle.domain.models import SubtitleSegment
    from video_subtitle.services.subtitle_planning_service import SubtitlePlanningResult

    source = tmp_path / "movie.mp4"
    source.write_bytes(b"video")
    wav = tmp_path / "prepared.wav"
    wav.write_bytes(b"wav")
    observed: dict[str, object] = {}
    planning_stages: list[str] = []

    monkeypatch.setattr(
        "video_subtitle.services.audio_service.AudioService.extract_audio",
        lambda self, video_path, progress_callback=None, should_stop=None: wav,
    )

    def fake_consensus(self, audio_path, media_path, callbacks):
        observed["audio"] = audio_path
        observed["media"] = media_path
        self._selected_asr_identity = "asr-consensus-v2:sensevoice-optimized"
        return (
            [SubtitleSegment(1, 0.0, 1.0, "こんにちは", language="ja")],
            "ja",
            ["diagnostic warning"],
            {"anchor_track_id": "primary", "candidate_artifacts": ["a.srt", "b.srt", "c.srt"]},
        )

    monkeypatch.setattr(
        "video_subtitle.services.task_service.TaskService._run_asr_consensus",
        fake_consensus,
    )
    def fake_plan(self, stage, segments, callbacks):
        planning_stages.append(stage)
        if stage == "pre":
            raise AssertionError("media consensus must not run the single-track pre-planner")
        return SubtitlePlanningResult(list(segments), [], {"enabled": False, "stage": stage})

    monkeypatch.setattr(
        "video_subtitle.services.task_service.TaskService._plan_subtitles",
        fake_plan,
    )
    monkeypatch.setattr(
        "video_subtitle.services.translation_service.TranslationService.translate",
        lambda self, source_path, segments, source_lang, glossary, callbacks: {1: "你好"},
    )

    service = TaskService(config_manager, workflow_config_patch("advanced"))
    result = service.run_video(source, None, DummyCallbacks())

    assert observed == {"audio": wav, "media": source}
    assert planning_stages == ["post"]
    assert result.original_srt == tmp_path / "movie_jp.srt"
    assert result.processing_summary["asr_consensus"]["anchor_track_id"] == "primary"
    assert result.selected_asr_model == "asr-consensus-v2:sensevoice-optimized"
    assert result.warnings == ["diagnostic warning"]


def test_advanced_consensus_requests_use_requested_and_auto_language(config_manager) -> None:
    from video_subtitle.config.workflows import workflow_config_patch

    patch = workflow_config_patch("advanced")
    patch["asr"] = {"preset": "sensevoice-optimized", "language": "ja"}
    service = TaskService(config_manager, patch)

    requests = service._asr_consensus_requests()

    assert [(track_id, item["preset"], item["language"]) for track_id, item in requests] == [
        ("primary", "sensevoice-optimized", "ja"),
        ("sensevoice-auto", "sensevoice-optimized", "auto"),
        ("large-v3-turbo", "large-v3-turbo", "ja"),
    ]
