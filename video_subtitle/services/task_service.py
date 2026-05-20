from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from video_subtitle.config.manager import ConfigManager
from video_subtitle.domain.enums import InputType, TaskStage, TaskStatus
from video_subtitle.domain.interfaces import TaskCallbacks
from video_subtitle.domain.models import SubtitleSegment, TaskProgress, TaskResult
from video_subtitle.infra.model_assets import asr_config_for_preset
from video_subtitle.services.asr_service import ASRService
from video_subtitle.services.audio_service import AudioService
from video_subtitle.services.cache_service import apply_translations
from video_subtitle.services.subtitle_service import SubtitleService
from video_subtitle.services.translation_service import TranslationInterrupted, TranslationService
from video_subtitle.utils.file_utils import chinese_srt_path, original_srt_path


logger = logging.getLogger(__name__)


def _coerce_seconds(value: object) -> float | None:
    """把 provider 上报的时间进度归一为秒，非法值不污染任务状态。"""

    if value is None:
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    return max(0.0, seconds)


@dataclass
class ManagedTask(TaskCallbacks):
    task_id: str
    file_path: Path
    input_type: InputType
    progress: TaskProgress = field(default_factory=TaskProgress)
    result: TaskResult | None = None
    error: str | None = None
    messages: list[dict[str, Any]] = field(default_factory=list)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    pause_event: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None
    created_at: float = field(default_factory=time.time)

    def on_stage(self, stage: TaskStage, detail: str = "") -> None:
        self.progress.stage = stage
        self.progress.detail = detail
        self.progress.updated_at = time.monotonic()
        self.messages.append({"type": "stage", "data": detail or stage.value})
        logger.info("任务 %s 进入阶段 %s：%s", self.task_id, stage.value, detail or stage.value)

    def on_progress(
        self,
        overall: int,
        stage_pct: int,
        detail: str,
        extra: dict | None = None,
    ) -> None:
        if overall:
            self.progress.overall_progress = max(0, min(100, overall))
        self.progress.stage_progress = max(0, min(100, stage_pct))
        self.progress.detail = detail
        if extra:
            self.progress.total_segments = int(extra.get("total_segments", self.progress.total_segments))
            self.progress.translated_count = int(extra.get("translated_count", self.progress.translated_count))
            if "processed_seconds" in extra:
                self.progress.processed_seconds = _coerce_seconds(extra.get("processed_seconds"))
            if "duration_seconds" in extra:
                self.progress.duration_seconds = _coerce_seconds(extra.get("duration_seconds"))
        self.progress.updated_at = time.monotonic()
        data = self.progress.to_message()
        data["detail"] = detail
        self.messages.append({"type": "progress", "data": data})
        if extra and ("processed_seconds" in extra or "duration_seconds" in extra):
            logger.info("任务 %s 对白识别进度：%s", self.task_id, detail)
        elif stage_pct in {0, 100}:
            logger.info("任务 %s 进度：%s", self.task_id, detail)

    def on_error(self, message: str) -> None:
        self.error = message
        self.messages.append({"type": "error", "data": message})
        logger.error("任务 %s 失败：%s", self.task_id, message)

    def should_stop(self) -> bool:
        return self.cancel_event.is_set()

    def should_pause(self) -> bool:
        return self.pause_event.is_set()

    def on_batch_complete(self, result_map: dict[int, str]) -> None:
        self.messages.append({"type": "batch_complete", "data": result_map})

    def pause(self) -> None:
        self.pause_event.set()
        self.progress.status = TaskStatus.PAUSED
        self.messages.append({"type": "paused", "data": {"can_resume": True}})

    def resume(self) -> None:
        self.pause_event.clear()
        if self.progress.status == TaskStatus.PAUSED:
            self.progress.status = TaskStatus.RUNNING
        self.messages.append({"type": "resumed", "data": None})

    def cancel(self) -> None:
        self.cancel_event.set()


class TaskService:
    def __init__(self, config: ConfigManager, task_config_patch: dict[str, Any] | None = None):
        self.config = config
        self.asr_config_override = (task_config_patch or {}).get("asr")
        self.audio = AudioService(config)
        self.asr = ASRService(config)
        self.subtitle = SubtitleService()
        self.translation = TranslationService(config)

    def _translation_enabled(self) -> bool:
        """读取全局翻译开关；旧配置缺少该字段时保持默认翻译行为。"""

        return bool(self.config.get().get("translation", {}).get("enabled", True))

    def run_video(
        self,
        video_path: Path,
        glossary: dict[str, str] | None,
        callbacks: TaskCallbacks,
    ) -> TaskResult:
        return self._run_media(video_path, "video", glossary, callbacks)

    def run_audio(
        self,
        audio_path: Path,
        glossary: dict[str, str] | None,
        callbacks: TaskCallbacks,
    ) -> TaskResult:
        return self._run_media(audio_path, "audio", glossary, callbacks)

    def _run_media(
        self,
        media_path: Path,
        input_type: str,
        glossary: dict[str, str] | None,
        callbacks: TaskCallbacks,
    ) -> TaskResult:
        started = time.monotonic()
        callbacks.on_stage(TaskStage.EXTRACTING_AUDIO, "正在准备音频")
        if input_type == "audio":
            audio_path = self.audio.prepare_audio(media_path, lambda pct, detail: callbacks.on_progress(15, pct, detail))
        else:
            audio_path = self.audio.extract_audio(media_path, lambda pct, detail: callbacks.on_progress(15, pct, detail))
        try:
            callbacks.on_stage(TaskStage.TRANSCRIBING, "正在识别对白")

            def report_asr_progress(pct: int, detail: str, extra: dict | None = None) -> None:
                callbacks.on_progress(45, pct, detail, extra)

            segments = self.asr.transcribe(
                audio_path,
                report_asr_progress,
                asr_config_override=self.asr_config_override,
            )
            callbacks.on_stage(TaskStage.POST_PROCESSING, "正在整理字幕时间轴")
            segments = self.subtitle.normalize_segments(segments)
            language = segments[0].language if segments else "auto"
            original_path = original_srt_path(media_path, language)
            callbacks.on_stage(TaskStage.WRITING_ORIGINAL, "正在写入原文字幕")
            self.subtitle.write_srt(original_path, segments, translated=False)
            result = self._translate_and_write(
                segments,
                media_path,
                input_type,
                language,
                glossary,
                callbacks,
                started,
                original_path,
            )
            return result
        finally:
            if not self.config.get().get("paths", {}).get("keep_temp_audio") and audio_path.exists():
                audio_path.unlink(missing_ok=True)

    def run_subtitle(
        self,
        subtitle_path: Path,
        source_lang: str | None,
        glossary: dict[str, str] | None,
        callbacks: TaskCallbacks,
    ) -> TaskResult:
        started = time.monotonic()
        callbacks.on_stage(TaskStage.POST_PROCESSING, "正在解析并整理字幕文件")
        segments = self.subtitle.parse_srt(subtitle_path, source_lang)
        original_count = len(segments)
        segments = self.subtitle.normalize_segments(segments)
        language = segments[0].language if segments else source_lang or "auto"
        cleaned_path = self.subtitle.cleaned_srt_path(subtitle_path)
        callbacks.on_stage(TaskStage.WRITING_ORIGINAL, "正在写入整理后的原文字幕")
        self.subtitle.write_srt(cleaned_path, segments, translated=False)
        callbacks.on_progress(
            45,
            100,
            f"字幕整理完成：{original_count} 条 -> {len(segments)} 条",
            {"total_segments": len(segments)},
        )
        return self._translate_and_write(
            segments,
            subtitle_path,
            "subtitle",
            language,
            glossary,
            callbacks,
            started,
            cleaned_path,
        )

    def _translate_and_write(
        self,
        segments: list[SubtitleSegment],
        source_path: Path,
        input_type: str,
        source_lang: str,
        glossary: dict[str, str] | None,
        callbacks: TaskCallbacks,
        started: float,
        original_path: Path | None,
    ) -> TaskResult:
        if callbacks.should_stop():
            raise TranslationInterrupted("任务已取消")
        if not self._translation_enabled():
            # 关闭翻译时仍保留识别/整理后的原文字幕作为任务输出，避免误写空译文文件。
            callbacks.on_stage(TaskStage.FINISHED, "任务完成，已跳过翻译")
            callbacks.on_progress(
                100,
                100,
                "任务完成，已跳过翻译",
                {"translated_count": 0, "total_segments": len(segments)},
            )
            return TaskResult(
                original_srt=original_path,
                chinese_srt=original_path or source_path,
                language=source_lang,
                segment_count=len(segments),
                elapsed=time.monotonic() - started,
            )
        callbacks.on_stage(TaskStage.TRANSLATING, "正在翻译字幕")
        callbacks.on_progress(50, 0, "准备翻译", {"total_segments": len(segments)})
        translations = self.translation.translate(
            source_path,
            segments,
            source_lang,
            glossary,
            callbacks,
        )
        apply_translations(segments, translations)
        callbacks.on_stage(TaskStage.WRITING_TRANSLATED, "正在写入中文字幕")
        output_path = chinese_srt_path(source_path, input_type)
        self.subtitle.write_srt(output_path, segments, translated=True)
        if len(translations) != len(segments):
            raise RuntimeError("中文字幕条数与原字幕条数不一致")
        self.translation.checkpoints.clear(source_path)
        callbacks.on_stage(TaskStage.FINISHED, "任务完成")
        callbacks.on_progress(100, 100, "任务完成", {"translated_count": len(segments), "total_segments": len(segments)})
        return TaskResult(
            original_srt=original_path,
            chinese_srt=output_path,
            language=source_lang,
            segment_count=len(segments),
            elapsed=time.monotonic() - started,
        )


class TaskRegistry:
    def __init__(self, config: ConfigManager):
        self.config = config
        self._tasks: dict[str, ManagedTask] = {}
        self._lock = threading.Lock()

    def create(
        self,
        file_path: Path,
        input_type: InputType,
        source_lang: str | None = None,
        glossary: dict[str, str] | None = None,
        asr_preset: str | None = None,
        asr_engine: str | None = None,
        asr_model: str | None = None,
    ) -> ManagedTask:
        task = ManagedTask(uuid.uuid4().hex, file_path, input_type)
        task.progress.status = TaskStatus.RUNNING
        task_config_patch: dict[str, Any] = {}
        if input_type in {InputType.VIDEO, InputType.AUDIO} and (asr_preset or asr_engine or asr_model):
            # 单任务请求只临时覆盖 ASR preset，不写入用户 config.json。
            task_config_patch["asr"] = asr_config_for_preset(asr_preset, engine=asr_engine, model=asr_model)
        service = TaskService(self.config, task_config_patch)
        logger.info(
            "创建任务 %s：type=%s path=%s asr_preset=%s",
            task.task_id,
            input_type.value,
            file_path,
            task_config_patch.get("asr", {}).get("preset", "config-default"),
        )

        def runner() -> None:
            try:
                if input_type == InputType.VIDEO:
                    task.result = service.run_video(file_path, glossary, task)
                elif input_type == InputType.AUDIO:
                    task.result = service.run_audio(file_path, glossary, task)
                else:
                    task.result = service.run_subtitle(file_path, source_lang, glossary, task)
                task.progress.status = TaskStatus.FINISHED
                task.messages.append(
                    {
                        "type": "finished",
                        "data": {
                            "original_srt": str(task.result.original_srt) if task.result.original_srt else None,
                            "chinese_srt": str(task.result.chinese_srt),
                            "language": task.result.language,
                            "segment_count": task.result.segment_count,
                            "elapsed": task.result.elapsed,
                        },
                    }
                )
                logger.info(
                    "任务 %s 完成：segments=%s output=%s elapsed=%.2fs",
                    task.task_id,
                    task.result.segment_count,
                    task.result.chinese_srt,
                    task.result.elapsed,
                )
            except TranslationInterrupted:
                task.progress.status = TaskStatus.CANCELLED if task.should_stop() else TaskStatus.PAUSED
                task.progress.stage = TaskStage.CANCELLED if task.should_stop() else TaskStage.PAUSED
                task.messages.append({"type": "cancelled" if task.should_stop() else "paused", "data": None})
                logger.info("任务 %s %s", task.task_id, "已取消" if task.should_stop() else "已暂停")
            except Exception as exc:
                task.progress.status = TaskStatus.FAILED
                task.progress.stage = TaskStage.FAILED
                task.on_error(str(exc))

        task.thread = threading.Thread(target=runner, name=f"task-{task.task_id}", daemon=True)
        with self._lock:
            self._tasks[task.task_id] = task
        task.thread.start()
        return task

    def get(self, task_id: str) -> ManagedTask | None:
        return self._tasks.get(task_id)

    def list(self) -> list[ManagedTask]:
        return list(self._tasks.values())

    def delete(self, task_id: str) -> bool:
        """删除任务：先取消运行中的任务，再从注册表移除。"""
        with self._lock:
            task = self._tasks.get(task_id)
            if not task:
                return False
            task.cancel()
            if task.thread and task.thread.is_alive():
                task.thread.join(timeout=3)
            del self._tasks[task_id]
            return True
