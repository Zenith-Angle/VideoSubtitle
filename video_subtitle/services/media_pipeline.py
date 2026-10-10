"""The single execution path for media and SRT: evidence, translation, layout, publish."""
from __future__ import annotations

import copy
from dataclasses import replace
from pathlib import Path
import time

from video_subtitle.config.content_profiles import normalize_content_profile
from video_subtitle.config.snapshot import TaskConfigSnapshot
from video_subtitle.domain.enums import TaskStage
from video_subtitle.domain.models import TaskResult
from video_subtitle.domain.subtitle_document import document_from_segments, document_json, parse_document
from video_subtitle.infra.errors import TranslationInterrupted
from video_subtitle.infra.model_assets import resolve_asr_preset
from video_subtitle.services.artifact_service import FinalSubtitlePublisher, build_output_layout
from video_subtitle.services.asr_service import ASRService
from video_subtitle.services.audio_service import AudioService
from video_subtitle.services.batch_translator import BatchTranslator
from video_subtitle.services.cue_builder import CueBuilder
from video_subtitle.services.speech_cache import SpeechCache
from video_subtitle.services.subtitle_service import SubtitleService
from video_subtitle.utils.file_utils import atomic_write_text, chinese_srt_path, original_srt_path


class TaskService:
    def __init__(self, config, task_config_patch=None):
        self.config = config
        self.task_config_patch = copy.deepcopy(task_config_patch or {})
        self._translation_config = TaskConfigSnapshot(config, self.task_config_patch)
        self.settings = self._translation_config.get()
        self.asr_config_override = self.task_config_patch.get("asr")
        self.audio = AudioService(self._translation_config)
        self.asr = ASRService(self._translation_config)
        self.subtitle = SubtitleService()
        self.builder = CueBuilder(line_chars=self.settings.get("translation", {}).get("line_chars", 22))
        self.workflow_mode = "direct"
        self.content_profile = normalize_content_profile(self.task_config_patch.get("content_profile"))
        self.target_language = self.settings.get("translation", {}).get("target_language", "zh")
        self.output_dir = Path(self.task_config_patch["output_dir"]) if self.task_config_patch.get("output_dir") else None
        self.translator = BatchTranslator(self.settings) if self._translation_enabled() else None
        self._publisher = FinalSubtitlePublisher()

    def _translation_enabled(self):
        return bool(self.settings.get("translation", {}).get("enabled", True))

    def _pause_gate(self, callbacks):
        if hasattr(callbacks, "wait_if_paused"):
            callbacks.wait_if_paused()
        else:
            while callbacks.should_pause():
                if callbacks.should_stop():
                    raise TranslationInterrupted("任务已取消")
                time.sleep(.05)
        if callbacks.should_stop():
            raise TranslationInterrupted("任务已取消")

    def _prepare_output_layout(self, source, callbacks):
        layout = build_output_layout(source, output_dir=self.output_dir,
            task_id=getattr(callbacks, "task_id", None),
            managed_output_dir=self.output_dir if self.task_config_patch.get("upload_id") else None)
        layout.ensure()
        return layout

    def _final_output_target(self, source, kind):
        return chinese_srt_path(source, kind, target_language=self.target_language,
            output_dir=self.output_dir if self.task_config_patch.get("upload_id") else None)

    def run_video(self, media_path, glossary, callbacks):
        return self._run_media(media_path, "video", glossary, callbacks)

    def run_audio(self, media_path, glossary, callbacks):
        return self._run_media(media_path, "audio", glossary, callbacks)

    def _run_media(self, source, kind, glossary, callbacks):
        started = time.monotonic()
        self._pause_gate(callbacks)
        layout = self._prepare_output_layout(source, callbacks)
        callbacks.on_stage(TaskStage.TRANSCRIBING, "检查识别缓存")
        gate = lambda: self._pause_gate(callbacks)
        cache = SpeechCache(layout.publish_dir.parent / "speech-cache-v1", source, self.settings.get("asr", {}), gate)
        transcript = cache.read()
        cached = transcript is not None
        audio = None
        try:
            if transcript is None:
                callbacks.on_stage(TaskStage.EXTRACTING_AUDIO, "准备识别音频")
                method = self.audio.prepare_audio if kind == "audio" else self.audio.extract_audio
                audio = method(source, progress_callback=lambda pct, text: callbacks.on_progress(round(pct * .15), pct, text),
                               should_stop=callbacks.should_stop)
                callbacks.on_stage(TaskStage.TRANSCRIBING, "识别带时间戳的原文")
                def progress(pct, text, extra=None):
                    gate()
                    callbacks.on_progress(15 + round(pct * .30), pct, text, extra)
                transcript = self.asr.transcribe_transcript(audio, progress, asr_config_override=self.asr_config_override)
                gate()
                cache.write(transcript)
            units = self.builder.from_transcript(transcript)
            asr_info = {"cached": cached, "provider": transcript.provider, "model": transcript.model_name,
                        "evidence": str(cache.path), "source_sha256": cache.source_hash,
                        "duration": transcript.duration, "raw_segments": len(transcript.segments)}
            callbacks.on_progress(45, 100, "原文识别完成" if not cached else "已恢复原文识别", {
                "total_segments": len(units), "duration_seconds": transcript.duration,
                "processed_seconds": transcript.duration})
            return self._finish(source, kind, transcript.language or "auto", units, glossary, callbacks, layout, started, asr_info)
        finally:
            self.asr.release_all()
            if audio and not self.settings.get("paths", {}).get("keep_temp_audio"):
                audio.unlink(missing_ok=True)

    def run_subtitle(self, source, source_lang, glossary, callbacks):
        started = time.monotonic()
        self._pause_gate(callbacks)
        layout = self._prepare_output_layout(source, callbacks)
        callbacks.on_stage(TaskStage.POST_PROCESSING, "读取字幕原文")
        units = self.builder.from_subtitles(self.subtitle.parse_srt(source, source_lang))
        return self._finish(source, "subtitle", source_lang or (units[0].language if units else "auto"),
                            units, glossary, callbacks, layout, started, {})

    def run_document(self, source, document, source_lang, glossary, callbacks):
        """Explicit recovery input: reuse raw ASR or a retained subtitle document."""
        started = time.monotonic()
        self._pause_gate(callbacks)
        layout = self._prepare_output_layout(source, callbacks)
        if "segments" in document:
            transcript = SpeechCache.validate(document)
            units = self.builder.from_transcript(transcript)
            language = transcript.language or source_lang
            info = {"provider": transcript.provider, "model": transcript.model_name, "recovered": True}
        else:
            _, restored = parse_document(document, language=source_lang)
            units = self.builder.from_subtitles(restored)
            language, info = source_lang, {"recovered": True}
        return self._finish(source, "video", language, units, glossary, callbacks, layout, started, info)

    def _finish(self, source, kind, language, units, glossary, callbacks, layout, started, asr_info):
        gate = lambda: self._pause_gate(callbacks)
        gate()
        callbacks.on_stage(TaskStage.WRITING_ORIGINAL, "保存原文与来源时间")
        original = original_srt_path(source, language, output_dir=layout.run_dir)
        atomic_write_text(original, self.subtitle.to_srt(self.builder.display(units)))
        atomic_write_text(layout.run_dir / "source-units.json", document_json(document_from_segments(units)))
        if hasattr(callbacks, "original_artifact"):
            callbacks.original_artifact = str(original)
        summary = {"workflow_mode": "direct", "asr": asr_info, "source_units": len(units)}
        output = original
        model = None
        warnings = []
        displayed = self.builder.display(units)
        if self.translator and units:
            callbacks.on_stage(TaskStage.TRANSLATING, "带上下文直接翻译")
            with self._publisher._target_lock(layout.publish_dir.parent / "translation-work"):
                result = self.translator.translate(units, target_language=self.target_language,
                    content_profile=self.content_profile, glossary=glossary,
                    checkpoint_dir=layout.publish_dir.parent / "direct-translation-cache", check_interrupt=gate,
                    on_update=getattr(callbacks, "on_agent_update", None),
                    on_progress=lambda done, total: callbacks.on_progress(45 + round(45 * done / total),
                        round(100 * done / total), f"翻译 {done}/{total} 个对白单元",
                        {"total_segments": total, "translated_count": done}))
            displayed = self.builder.display(result.segments, translated=True)
            model = result.model
            warnings = self.translator.warnings
            atomic_write_text(layout.run_dir / "translated-units.json", result.json_text)
            summary["translation"] = {"completion_requests": result.completion_requests,
                "provider_attempts": result.provider_attempts, "provider": result.provider,
                "model": model, "usage_tokens": getattr(self.translator.completion_client, "usage_totals", {})}
            summary["agent"] = self.translator.agent_summary
        if self.translator:
            gate()
            callbacks.on_stage(TaskStage.WRITING_TRANSLATED, "排版并发布字幕")
            staging = layout.run_dir / "translated.srt"
            atomic_write_text(staging, self.subtitle.to_srt(displayed))
            output = self._publisher.publish(staging, source_path=source,
                target_path=self._final_output_target(source, kind), publish_dir=layout.publish_dir,
                task_id=getattr(callbacks, "task_id", None))
        report = self.builder.report(displayed)
        atomic_write_text(layout.run_dir / "display-cues.json", document_json(document_from_segments(
            [replace(s, timing_spans=()) for s in displayed])))
        summary["layout"] = report
        callbacks.on_stage(TaskStage.FINISHED, "任务完成")
        if self.translator and self.translator.agent_summary:
            self.translator.agent_summary.update(action="published", message="字幕已发布")
            summary["agent"] = dict(self.translator.agent_summary)
            if hasattr(callbacks, "on_agent_update"):
                callbacks.on_agent_update(self.translator.agent_summary)
        atomic_write_text(layout.run_dir / "run-summary.json", document_json(summary))
        callbacks.on_progress(100, 100, "任务完成", {"total_segments": len(units),
                              "translated_count": len(units) if self.translator else 0})
        return TaskResult(original, output, language, len(displayed), time.monotonic() - started,
                          warnings, summary, asr_info.get("model"), model)
