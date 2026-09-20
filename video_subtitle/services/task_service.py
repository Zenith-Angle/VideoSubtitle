from __future__ import annotations

from video_subtitle.utils.file_utils import atomic_write_text

import logging
import copy
import hashlib
import json
import inspect
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from video_subtitle.config.manager import ConfigManager, REMOTE_PROVIDERS
from video_subtitle.config.content_profiles import normalize_content_profile
from video_subtitle.config.workflows import DEEPSEEK_PROFILE_ID, normalize_workflow_mode, workflow_config_patch
from video_subtitle.domain.enums import InputType, TaskStage, TaskStatus
from video_subtitle.domain.interfaces import TaskCallbacks
from video_subtitle.domain.models import SubtitleSegment, TaskProgress, TaskResult
from video_subtitle.infra.model_assets import asr_config_for_preset, resolve_asr_preset
from video_subtitle.services.advanced_pipeline_service import (
    JsonSubtitlePipelineService,
    document_from_segments,
    parse_document,
    document_json,
)
from video_subtitle.services.asr_service import ASRService
from video_subtitle.services.audio_service import AudioService
from video_subtitle.services.subtitle_service import SubtitleService
from video_subtitle.infra.errors import TranslationInterrupted, AgentNeedsAttention
from video_subtitle.services.artifact_service import (
    FinalSubtitlePublisher,
    OutputLayout,
    OutputReservation,
    build_output_layout,
)
from video_subtitle.services.upload_service import UploadStore
from video_subtitle.utils.file_utils import (
    chinese_srt_path,
    language_suffix,
    normalize_subtitle_stem,
    original_srt_path,
)


logger = logging.getLogger(__name__)


def _merge_config(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge_config(base[key], value)
        elif value is not None:
            base[key] = copy.deepcopy(value)
    return base


def _quality_first_asr_selection(
    config: dict[str, Any],
    *,
    input_type: InputType,
    content_profile: str,
    source_lang: str | None,
    asr_preset: str | None,
    asr_engine: str | None,
    asr_model: str | None,
) -> tuple[dict[str, str] | None, str | None]:
    """Choose a safer legacy default without overriding an explicit task choice."""

    if input_type not in {InputType.VIDEO, InputType.AUDIO} or content_profile != "jav":
        return None, None
    if asr_preset or asr_engine or asr_model:
        return None, None
    normalized_language = (source_lang or "auto").strip().lower().replace("_", "-")
    if normalized_language not in {"", "auto", "ja", "ja-jp"}:
        return None, None
    asr = config.get("asr") if isinstance(config.get("asr"), dict) else {}
    configured = resolve_asr_preset(
        asr.get("preset") or asr.get("asr_preset"),
        engine=asr.get("engine"),
        model=asr.get("model"),
    )
    if configured.name != "sensevoice-optimized":
        return None, None
    return (
        asr_config_for_preset("large-v3"),
        "JAV 日语任务未指定 ASR，已从旧版 SenseVoice 默认切换到 Whisper Large V3",
    )


class _TaskConfigView:
    """Read-only config facade applying one task's immutable effective patch."""

    def __init__(self, base: ConfigManager, patch: dict[str, Any]):
        self._base = base
        self._snapshot = _merge_config(base.get(), copy.deepcopy(patch))

    def get(self) -> dict[str, Any]:
        return copy.deepcopy(self._snapshot)

    def model_dir(self) -> Path:
        return ConfigManager.model_dir(self)

    def cache_dir(self) -> Path:
        return ConfigManager.cache_dir(self)

    def ffmpeg_path(self) -> str:
        return ConfigManager.ffmpeg_path(self)

    def ffprobe_path(self) -> str:
        return ConfigManager.ffprobe_path(self)

    def __getattr__(self, name: str):
        return getattr(self._base, name)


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
    output_dir: Path | None = None
    target_language: str = "zh"
    translation_profile: str | None = None
    fallback_chain: list[str] = field(default_factory=list)
    workflow_mode: str = "single_track"
    content_profile: str = "general"
    config_snapshot: dict[str, Any] = field(default_factory=dict)
    upload_id: str | None = None
    agent: dict[str, Any] = field(default_factory=dict)
    original_artifact: str | None = None
    request_options: dict[str, Any] = field(default_factory=dict)
    _runner: Any = field(default=None, repr=False, compare=False)
    _persist: Any = field(default=None, repr=False, compare=False)
    _state_lock: threading.RLock = field(default_factory=threading.RLock, repr=False, compare=False)
    _pause_announced: bool = field(default=False, repr=False, compare=False)
    _max_messages: int = field(default=1000, repr=False, compare=False)
    _message_sequence: int = field(default=0, repr=False, compare=False)

    def _append_message(self, message: dict[str, Any]) -> None:
        with self._state_lock:
            self._message_sequence += 1
            self.messages.append({"sequence": self._message_sequence, **message})
            if len(self.messages) > self._max_messages:
                del self.messages[: len(self.messages) - self._max_messages]

    def messages_since(self, sequence: int) -> list[dict[str, Any]]:
        with self._state_lock:
            return [copy.deepcopy(message) for message in self.messages if int(message.get("sequence", 0)) > sequence]

    def _set_status(self, status: TaskStatus, stage: TaskStage | None = None) -> None:
        with self._state_lock:
            self.progress.status = status
            if stage is not None:
                if stage != self.progress.stage:
                    self.progress.stage_progress = 0
                    self.progress.processed_seconds = None
                    self.progress.duration_seconds = None
                self.progress.stage = stage
            self.progress.updated_at = time.monotonic()

    def wait_if_paused(self) -> None:
        """Cooperative pause gate used at every pipeline boundary.

        A pause request does not unwind the worker. The status changes to paused only
        after the worker reaches this gate, and the same thread continues on resume.
        """
        while self.pause_event.is_set() and not self.cancel_event.is_set():
            with self._state_lock:
                if not self._pause_announced:
                    self.progress.status = TaskStatus.PAUSED
                    self.progress.stage = TaskStage.PAUSED
                    self._append_message({"type": "paused", "data": {"can_resume": True}})
                    self._pause_announced = True
            time.sleep(0.05)
        if self.cancel_event.is_set():
            raise TranslationInterrupted("任务已取消")
        with self._state_lock:
            if self._pause_announced:
                self.progress.status = TaskStatus.RUNNING
                self._append_message({"type": "resumed", "data": None})
                self._pause_announced = False

    def snapshot(self) -> dict[str, Any]:
        with self._state_lock:
            progress = self.progress.to_message()
            result = None
            if self.result:
                result = {
                    "original_srt": str(self.result.original_srt) if self.result.original_srt else None,
                    "chinese_srt": str(self.result.chinese_srt),
                    "language": self.result.language,
                    "segment_count": self.result.segment_count,
                    "elapsed": self.result.elapsed,
                    "warnings": list(self.result.warnings),
                    "processing_summary": copy.deepcopy(self.result.processing_summary),
                    "selected_asr_model": self.result.selected_asr_model,
                    "selected_translation_model": self.result.selected_translation_model,
                }
            output_path = result["chinese_srt"] if result else None
            status = self.progress.status.value
            selected_asr_model = result.get("selected_asr_model") if result else None
            if selected_asr_model is None and self.input_type in {InputType.VIDEO, InputType.AUDIO}:
                selected_asr_model = (self.config_snapshot.get("asr") or {}).get("model")
            return {
                "task_id": self.task_id,
                "id": self.task_id,
                "file_path": str(self.file_path),
                "input_path": str(self.file_path),
                "name": self.file_path.name,
                "input_type": self.input_type.value,
                "status": "completed" if status == "finished" else ("queued" if status == "pending" else status),
                "stage": self.progress.stage.value,
                "progress": progress,
                "overall_progress": self.progress.overall_progress,
                "stage_progress": self.progress.stage_progress,
                "stage_detail": self.progress.detail,
                "total_segments": self.progress.total_segments,
                "translated_count": self.progress.translated_count,
                "processed_seconds": self.progress.processed_seconds,
                "duration_seconds": self.progress.duration_seconds,
                "message": self.error or self.progress.detail,
                "output_path": output_path,
                "output_dir": str(self.output_dir) if self.output_dir else None,
                "target_language": self.target_language,
                "translation_profile": self.translation_profile,
                "fallback_chain": list(self.fallback_chain),
                "workflow_mode": self.workflow_mode,
                "content_profile": self.content_profile,
                "error": self.error,
                "warnings": list(result.get("warnings", [])) if result else [],
                "processing_summary": copy.deepcopy(result.get("processing_summary", {})) if result else {},
                "selected_asr_model": selected_asr_model,
                "selected_translation_model": result.get("selected_translation_model") if result else None,
                "upload_id": self.upload_id,
                "result": result,
                "agent": copy.deepcopy(self.agent),
            }

    def on_agent_update(self, summary: dict) -> None:
        with self._state_lock:
            self.agent = copy.deepcopy(summary)
        self._append_message({"type": "agent", "data": summary})
        if self._persist:
            self._persist(self)

    def on_stage(self, stage: TaskStage, detail: str = "") -> None:
        self.wait_if_paused()
        with self._state_lock:
            self.progress.stage = stage
            self.progress.stage_progress = 0
            self.progress.processed_seconds = None
            self.progress.duration_seconds = None
            self.progress.detail = detail
            self.progress.updated_at = time.monotonic()
        self._append_message({"type": "stage", "data": detail or stage.value})
        logger.info("任务 %s 进入阶段 %s：%s", self.task_id, stage.value, detail or stage.value)

    def on_progress(
        self,
        overall: int,
        stage_pct: int,
        detail: str,
        extra: dict | None = None,
    ) -> None:
        self.wait_if_paused()
        with self._state_lock:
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
        self._append_message({"type": "progress", "data": data})
        if extra and ("processed_seconds" in extra or "duration_seconds" in extra):
            logger.info("任务 %s 对白识别进度：%s", self.task_id, detail)
        elif stage_pct in {0, 100}:
            logger.info("任务 %s 进度：%s", self.task_id, detail)

    def on_error(self, message: str) -> None:
        with self._state_lock:
            self.error = message
            self.progress.detail = message
            self.progress.updated_at = time.monotonic()
        self._append_message({"type": "error", "data": message})
        logger.error("任务 %s 失败：%s", self.task_id, message)

    def should_stop(self) -> bool:
        return self.cancel_event.is_set()

    def should_pause(self) -> bool:
        return self.pause_event.is_set()

    def on_batch_complete(self, result_map: dict[int, str]) -> None:
        self._append_message({"type": "batch_complete", "data": result_map})

    def pause(self) -> bool:
        with self._state_lock:
            if self.progress.status in {TaskStatus.FINISHED, TaskStatus.FAILED, TaskStatus.CANCELLED}:
                return False
            self.pause_event.set()
            return True

    def resume(self) -> bool:
        with self._state_lock:
            if self.progress.status in {TaskStatus.NEEDS_ATTENTION, TaskStatus.FAILED, TaskStatus.CANCELLED} and self._runner:
                if self.thread and self.thread.is_alive():
                    return False
                self.cancel_event.clear()
                self.pause_event.clear()
                self.error = None
                self.progress.status = TaskStatus.RUNNING
                self.thread = threading.Thread(target=self._runner, name=f"task-{self.task_id}", daemon=True)
                self.thread.start()
                return True
            if self.progress.status in {TaskStatus.FINISHED, TaskStatus.FAILED, TaskStatus.CANCELLED}:
                return False
            self.pause_event.clear()
            if self.progress.status == TaskStatus.PAUSED:
                self.progress.status = TaskStatus.RUNNING
            if self._pause_announced:
                self._append_message({"type": "resumed", "data": None})
                self._pause_announced = False
            return True

    def cancel(self) -> bool:
        with self._state_lock:
            if self.progress.status in {TaskStatus.FINISHED, TaskStatus.FAILED, TaskStatus.CANCELLED}:
                return False
            self.cancel_event.set()
            self.pause_event.clear()
            if not self.thread or not self.thread.is_alive():
                self._set_status(TaskStatus.CANCELLED, TaskStage.CANCELLED)
                if self._persist:
                    self._persist(self)
            return True


class TaskService:
    def __init__(self, config: ConfigManager, task_config_patch: dict[str, Any] | None = None):
        self.config = config
        self.task_config_patch = copy.deepcopy(task_config_patch or {})
        self.asr_config_override = self.task_config_patch.get("asr")
        translation_patch = self.task_config_patch.get("translation") or {}
        self.target_language = str(translation_patch.get("target_language") or "zh")
        self.output_dir = Path(self.task_config_patch["output_dir"]) if self.task_config_patch.get("output_dir") else None
        self._translation_config = _TaskConfigView(config, self.task_config_patch)
        self.audio = AudioService(self._translation_config)
        self.asr = ASRService(self._translation_config)
        self.subtitle = SubtitleService()
        self.target_language = str(self._translation_config.get().get("translation", {}).get("target_language") or "zh")
        self.workflow_mode = normalize_workflow_mode(
            self._translation_config.get().get("workflow", {}).get("mode"),
            default="basic",
        )
        self.content_profile = normalize_content_profile(self.task_config_patch.get("content_profile"))
        self.json_pipeline: JsonSubtitlePipelineService | None = None
        if self._translation_enabled():
            pipeline_config = copy.deepcopy(
                self._translation_config.get().get("json_pipeline", {})
            )
            self.json_pipeline = JsonSubtitlePipelineService(
                self._translation_config,
                pipeline_config,
            )
        self._selected_asr_identity: str | None = None
        self._selected_translation_identity: str | None = None
        self._output_layout: OutputLayout | None = None
        self._publisher = FinalSubtitlePublisher()

    def _prepare_output_layout(self, source_path: Path, callbacks: TaskCallbacks) -> OutputLayout:
        """Create the retained per-source run tree before writing any artifact."""

        task_id = getattr(callbacks, "task_id", None)
        managed_output = self.output_dir if self.task_config_patch.get("upload_id") else None
        layout = build_output_layout(
            source_path,
            output_dir=self.output_dir,
            task_id=str(task_id) if task_id else None,
            managed_output_dir=managed_output,
        )
        layout.ensure()
        self._output_layout = layout
        return layout

    def _layout_for(self, source_path: Path, callbacks: TaskCallbacks) -> OutputLayout:
        if self._output_layout is None or self._output_layout.source_path != Path(source_path).expanduser().resolve(strict=False):
            return self._prepare_output_layout(source_path, callbacks)
        return self._output_layout

    def _final_output_target(self, source_path: Path, input_type: str) -> Path:
        # Only browser uploads may publish under the managed output root. A
        # local explicit output_dir selects temporary storage, never the final
        # subtitle destination.
        target_dir = self.output_dir if self.task_config_patch.get("upload_id") else source_path.parent
        return chinese_srt_path(
            source_path,
            input_type,
            output_dir=target_dir,
            target_language=self.target_language,
        )

    def _publish_translation(
        self,
        staging_path: Path,
        source_path: Path,
        input_type: str,
        callbacks: TaskCallbacks,
    ) -> Path:
        self._pause_gate(callbacks)
        layout = self._layout_for(source_path, callbacks)
        target = self._final_output_target(source_path, input_type)
        return self._publisher.publish(
            staging_path,
            source_path=source_path,
            target_path=target,
            publish_dir=layout.publish_dir,
            task_id=getattr(callbacks, "task_id", None),
        )

    def _selected_asr_model(self) -> str | None:
        if self._selected_asr_identity:
            return self._selected_asr_identity
        selected = getattr(self.asr, "last_model", None)
        if selected:
            return str(selected)
        cfg = self._translation_config.get()
        asr = {**cfg.get("asr", {}), **(self.asr_config_override or {})}
        try:
            preset = resolve_asr_preset(
                asr.get("preset") or asr.get("asr_preset"),
                engine=asr.get("engine"),
                model=asr.get("model"),
            )
            return str(preset.model_name)
        except Exception:
            return str(asr.get("model") or asr.get("preset") or "") or None

    def _selected_translation_model(self) -> str | None:
        if self._selected_translation_identity:
            return self._selected_translation_identity
        return None

    def _write_text_artifact(
        self,
        preferred: Path,
        text: str,
        *,
        role: str,
        selected_model: str | None,
        source_path: Path,
        callbacks: TaskCallbacks,
    ) -> Path:
        reservation = OutputReservation.reserve(
            preferred,
            selected_model=selected_model,
            role=role,
            source=source_path,
            task=getattr(callbacks, "task_id", None),
        )
        try:
            return reservation.commit_text(text)
        except Exception:
            reservation.abort()
            raise

    def _write_srt(
        self,
        preferred: Path,
        segments: list[SubtitleSegment],
        *,
        translated: bool,
        role: str,
        selected_model: str | None,
        source_path: Path,
        callbacks: TaskCallbacks,
    ) -> Path:
        task_id = getattr(callbacks, "task_id", None)
        reservation = OutputReservation.reserve(
            preferred,
            selected_model=selected_model,
            role=role,
            source=source_path,
            task=task_id,
        )
        try:
            text = self.subtitle.to_srt(segments, translated=translated)
            return reservation.commit_text(text)
        except Exception:
            reservation.abort()
            raise

    def _pause_gate(self, callbacks: TaskCallbacks) -> None:
        gate = getattr(callbacks, "wait_if_paused", None)
        if gate:
            gate()
            return
        while callbacks.should_pause():
            if callbacks.should_stop():
                raise TranslationInterrupted("任务已取消")
            time.sleep(0.05)
        if callbacks.should_stop():
            raise TranslationInterrupted("任务已取消")

    def _prepare_audio(self, media_path: Path, input_type: str, callbacks: TaskCallbacks) -> Path:
        method = self.audio.prepare_audio if input_type == "audio" else self.audio.extract_audio
        progress = lambda pct, detail: callbacks.on_progress(15, pct, detail)
        kwargs = {"progress_callback": progress}
        if "should_stop" in inspect.signature(method).parameters:
            kwargs["should_stop"] = callbacks.should_stop
        return method(media_path, **kwargs)

    def _translation_enabled(self) -> bool:
        """读取全局翻译开关；旧配置缺少该字段时保持默认翻译行为。"""

        return bool(self._translation_config.get().get("translation", {}).get("enabled", True))

    def _arrange_segments(self, segments: list[SubtitleSegment]) -> list[SubtitleSegment]:
        return self.subtitle.basic_segments(segments)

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
        self._pause_gate(callbacks)
        self._prepare_output_layout(media_path, callbacks)
        if self._translation_enabled():
            if self.json_pipeline is None:
                raise RuntimeError("字幕 JSON 翻译管线未初始化")
            self.json_pipeline.ensure_available()
        audio_path = None
        try:
            self._pause_gate(callbacks)
            callbacks.on_stage(TaskStage.TRANSCRIBING, "正在识别对白")

            def report_asr_progress(pct: int, detail: str, extra: dict | None = None) -> None:
                self._pause_gate(callbacks)
                callbacks.on_progress(15 + round(30 * max(0, min(100, pct)) / 100), pct, detail, extra)

            layout = self._layout_for(media_path, callbacks)
            with media_path.open("rb") as handle:
                source_hash = hashlib.file_digest(handle, "sha256").hexdigest()
            speech_identity = json.dumps(["word-timed-speech-v3", source_hash,
                self._translation_config.get().get("asr", {})], sort_keys=True, default=str)
            speech_key = hashlib.sha256(speech_identity.encode()).hexdigest()
            speech_cache = layout.publish_dir.parent / "speech-cache" / (speech_key + ".json")
            segments = None
            if speech_cache.is_file():
                try:
                    cached = json.loads(speech_cache.read_text(encoding="utf-8"))
                    _, restored = parse_document(cached["document"], language=cached["language"])
                    payload_hash = hashlib.sha256(document_json(cached["document"]).encode()).hexdigest()
                    if payload_hash == cached["document_sha256"]:
                        segments = list(restored)
                        callbacks.on_progress(45, 100, "已恢复完整识别进度", {"total_segments": len(segments)})
                except (OSError, ValueError, KeyError, TypeError):
                    logger.warning("ASR checkpoint failed validation; recognizing the full source again")
            if segments is None:
                callbacks.on_stage(TaskStage.EXTRACTING_AUDIO, "正在准备音频")
                audio_path = self._prepare_audio(media_path, input_type, callbacks)
                callbacks.on_stage(TaskStage.TRANSCRIBING, "正在识别对白")
                segments = self.asr.transcribe(audio_path, report_asr_progress,
                                               asr_config_override=self.asr_config_override)
                self._pause_gate(callbacks)
                segments = self._arrange_segments(segments)
                document = document_from_segments(segments)
                speech_cache.parent.mkdir(parents=True, exist_ok=True)
                atomic_write_text(speech_cache, json.dumps({"document": document,
                    "language": segments[0].language if segments else "auto",
                    "document_sha256": hashlib.sha256(document_json(document).encode()).hexdigest()}, ensure_ascii=False))
            language = segments[0].language if segments else "auto"
            layout = self._layout_for(media_path, callbacks)
            original_path = original_srt_path(media_path, language, output_dir=layout.run_dir)
            callbacks.on_stage(TaskStage.WRITING_ORIGINAL, "正在写入原文字幕")
            original_path = self._write_srt(
                original_path,
                segments,
                translated=False,
                role="original",
                selected_model=self._selected_asr_model(),
                source_path=media_path,
                callbacks=callbacks,
            )

            def recheck_cues(cues):
                nonlocal audio_path
                if audio_path is None:
                    callbacks.on_stage(TaskStage.EXTRACTING_AUDIO, "正在准备局部复听音频")
                    audio_path = self._prepare_audio(media_path, input_type, callbacks)
                    callbacks.on_stage(TaskStage.TRANSLATING, "正在复听疑点对白")
                return self._recheck_audio(audio_path, cues, language, callbacks)

            result = self._translate_source_document(
                segments,
                media_path,
                input_type,
                language,
                glossary,
                callbacks,
                started,
                original_path,
                recheck_audio=recheck_cues,
            )
            return result
        finally:
            self.asr.release_all()
            if audio_path and not self._translation_config.get().get("paths", {}).get("keep_temp_audio") and audio_path.exists():
                audio_path.unlink(missing_ok=True)

    def run_subtitle(
        self,
        subtitle_path: Path,
        source_lang: str | None,
        glossary: dict[str, str] | None,
        callbacks: TaskCallbacks,
    ) -> TaskResult:
        started = time.monotonic()
        layout = self._prepare_output_layout(subtitle_path, callbacks)
        self._pause_gate(callbacks)
        callbacks.on_stage(TaskStage.POST_PROCESSING, "正在解析并整理字幕文件")
        segments = self.subtitle.parse_srt(subtitle_path, source_lang)
        original_count = len(segments)
        segments = self._arrange_segments(segments)
        language = segments[0].language if segments else source_lang or "auto"
        cleaned_path = layout.run_dir / f"{normalize_subtitle_stem(subtitle_path.stem)}{language_suffix(language)}.srt"
        callbacks.on_stage(TaskStage.WRITING_ORIGINAL, "正在写入整理后的原文字幕")
        cleaned_path = self._write_srt(
            cleaned_path,
            segments,
            translated=False,
            role="original",
            selected_model=self._selected_translation_model(),
            source_path=subtitle_path,
            callbacks=callbacks,
        )
        callbacks.on_progress(
            45,
            100,
            f"字幕整理完成：{original_count} 条 -> {len(segments)} 条",
            {"total_segments": len(segments)},
        )
        self._pause_gate(callbacks)
        return self._translate_source_document(
            segments,
            subtitle_path,
            "subtitle",
            language,
            glossary,
            callbacks,
            started,
            cleaned_path,
        )

    def _recheck_audio(self, audio_path: Path, cues, source_lang: str, callbacks):
        """Re-listen only to requested cue intervals using the same local model and audio track."""
        import soundfile as sf
        import tempfile
        restored = {}
        with sf.SoundFile(str(audio_path)) as audio:
            for cue in cues[:6]:
                self._pause_gate(callbacks)
                start = max(0, cue["start_ms"] / 1000 - 2)
                end = min(len(audio) / audio.samplerate, cue["end_ms"] / 1000 + 2)
                if end - start > 30:
                    continue
                audio.seek(int(start * audio.samplerate))
                samples = audio.read(int((end - start) * audio.samplerate), dtype="float32")
                with tempfile.TemporaryDirectory(prefix="videosubtitle-relisten-") as directory:
                    clip = Path(directory) / "cue.wav"
                    sf.write(str(clip), samples, audio.samplerate)
                    transcript = self.asr.transcribe_transcript(clip,
                        asr_config_override={**(self.asr_config_override or {}), "language": source_lang})
                    words = [word for segment in transcript.segments for word in segment.words
                        if cue["start_ms"] / 1000 - .2 <= start + (word["start"] + word["end"]) / 2 <= cue["end_ms"] / 1000 + .2]
                    text = "".join(str(w["word"]) for w in words).strip()
                    if text:
                        restored[cue["id"]] = text
        return restored

    def _translate_source_document(
        self,
        segments: list[SubtitleSegment],
        source_path: Path,
        input_type: str,
        source_lang: str,
        glossary: dict[str, str] | None,
        callbacks: TaskCallbacks,
        started: float,
        original_path: Path,
        recheck_audio=None,
    ) -> TaskResult:
        selected_asr_model = self._selected_asr_model() if input_type in {"video", "audio"} else None
        source_document = document_from_segments(segments)
        if isinstance(callbacks, ManagedTask):
            callbacks.original_artifact = str(original_path)
        original_json_path = self._write_text_artifact(
            original_path.with_suffix(".json"),
            document_json(source_document),
            role="basic_source_json",
            selected_model=selected_asr_model,
            source_path=source_path,
            callbacks=callbacks,
        )
        pipeline_summary: dict[str, Any] = {
            "mode": self.workflow_mode,
            "schema_version": source_document["schema_version"],
            "completion_requests": 0,
            "source": {
                "json": str(original_json_path),
                "srt": str(original_path),
                "cue_count": len(segments),
            },
        }
        self._pause_gate(callbacks)
        if callbacks.should_stop():
            raise TranslationInterrupted("任务已取消")
        if not self._translation_enabled():
            callbacks.on_stage(TaskStage.FINISHED, "任务完成，已跳过翻译")
            callbacks.on_progress(
                100,
                100,
                "任务完成，已跳过翻译",
                {"translated_count": 0, "total_segments": len(segments)},
            )
            return TaskResult(
                original_srt=original_path,
                chinese_srt=original_path,
                language=source_lang,
                segment_count=len(segments),
                elapsed=time.monotonic() - started,
                warnings=[],
                processing_summary={
                    "workflow_mode": self.workflow_mode,
                    "json_pipeline": pipeline_summary,
                    "artifact_manifest": pipeline_summary,
                    "selected_asr_model": selected_asr_model,
                    "selected_translation_model": None,
                },
                selected_asr_model=selected_asr_model,
                selected_translation_model=None,
            )
        if self.json_pipeline is None:
            raise RuntimeError("整片 JSON 翻译管线未初始化")
        callbacks.on_stage(TaskStage.TRANSLATING, "正在翻译中文字幕")
        callbacks.on_progress(
            45,
            0,
            "正在提交字幕 JSON（按服务限制自动分段）",
            {"total_segments": len(segments)},
        )
        translated = self.json_pipeline.translate(
            source_document,
            content_profile=self.content_profile,
            glossary=glossary,
            target_language=self.target_language,
            source_stage="source",
            checkpoint_dir=self._layout_for(source_path, callbacks).publish_dir.parent / "translation-cache",
            on_activity=lambda text: callbacks.on_stage(TaskStage.TRANSLATING, text),
            on_agent_update=getattr(callbacks, "on_agent_update", None),
            recheck_audio=recheck_audio,
            check_interrupt=lambda: self._pause_gate(callbacks),
            on_chunk_complete=lambda done, total: callbacks.on_progress(
                45 + round(45 * done / total), round(100 * done / total),
                f"字幕翻译与审校 {done}/{total}",
                {"translated_count": done, "total_segments": total},
            ),
        )
        self._selected_translation_identity = translated.model
        self._pause_gate(callbacks)
        layout = self._layout_for(source_path, callbacks)
        target_path = self._final_output_target(source_path, input_type)
        staging_path = layout.run_dir / target_path.name
        translated_json_path = self._write_text_artifact(
            staging_path.with_suffix(".json"),
            translated.json_text,
            role="basic_translated_json",
            selected_model=translated.model,
            source_path=source_path,
            callbacks=callbacks,
        )
        callbacks.on_stage(TaskStage.WRITING_TRANSLATED, "正在写入中文字幕")
        staging_path = self._write_srt(
            staging_path,
            list(translated.segments),
            translated=False,
            role="translation",
            selected_model=translated.model,
            source_path=source_path,
            callbacks=callbacks,
        )
        output_path = self._publish_translation(
            staging_path,
            source_path,
            input_type,
            callbacks,
        )
        audit_path = layout.run_dir / "translation_audit.json"
        atomic_write_text(audit_path, json.dumps(getattr(self.json_pipeline, "review_changes", []), ensure_ascii=False, indent=2))
        pipeline_summary["quality"] = {
            "audit_path": str(audit_path),
            "automatic_review": bool(getattr(self.json_pipeline, "quality_review", False)),
            "edited_cue_count": len(getattr(self.json_pipeline, "edited_cue_ids", [])),
            "audio_recheck_count": getattr(self.json_pipeline, "audio_recheck_count", 0),
            "usage_tokens": dict(getattr(getattr(self.json_pipeline, "completion_client", None), "usage_totals", {})),
        }
        pipeline_summary["agent"] = getattr(self.json_pipeline, "agent_summary", {})
        pipeline_summary["completion_requests"] = translated.completion_requests
        pipeline_summary["provider_attempts"] = translated.provider_attempts
        pipeline_summary["translation"] = {
            "provider": translated.provider,
            "model": translated.model,
            "finish_reason": translated.finish_reason,
            "json": str(translated_json_path),
            "srt": str(output_path),
            "cue_count": len(translated.segments),
            "completion_requests": translated.completion_requests,
            "provider_attempts": translated.provider_attempts,
            "attempts": list(translated.attempts),
        }
        callbacks.on_stage(TaskStage.FINISHED, "任务完成")
        callbacks.on_progress(
            100,
            100,
            "任务完成",
            {"translated_count": len(translated.segments), "total_segments": len(translated.segments)},
        )
        return TaskResult(
            original_srt=original_path,
            chinese_srt=output_path,
            language=source_lang,
            segment_count=len(translated.segments),
            elapsed=time.monotonic() - started,
            warnings=list(getattr(self.json_pipeline, "warnings", [])),
            processing_summary={
                "workflow_mode": self.workflow_mode,
                "json_pipeline": pipeline_summary,
                "artifact_manifest": pipeline_summary,
                "selected_asr_model": selected_asr_model,
                "selected_translation_model": self._selected_translation_model(),
            },
            selected_asr_model=selected_asr_model,
            selected_translation_model=self._selected_translation_model(),
        )


class TaskRegistry:
    def __init__(self, config: ConfigManager, upload_store: UploadStore | None = None):
        self.config = config
        self.upload_store = upload_store
        self._tasks: dict[str, ManagedTask] = {}
        self._lock = threading.Lock()
        self._store = config.cache_dir() / "agent-tasks"
        self._store.mkdir(parents=True, exist_ok=True)
        self._restore()

    def _save(self, task: ManagedTask) -> None:
        # Task options contain selectors and source paths, never provider credentials.
        with task._state_lock:
            record = {"task_id": task.task_id, "file_path": str(task.file_path),
                "input_type": task.input_type.value, "options": task.request_options,
                "snapshot": task.snapshot(), "original_artifact": task.original_artifact}
            atomic_write_text(self._store / f"{task.task_id}.json", json.dumps(record, ensure_ascii=False))

    def _restore(self) -> None:
        for path in self._store.glob('*.json'):
            try:
                record = json.loads(path.read_text(encoding='utf-8'))
                task_id = record['task_id']
                if not task_id.isalnum() or path.stem != task_id:
                    continue
                task = self.create(Path(record['file_path']), InputType(record['input_type']),
                    **record['options'], _task_id=task_id, _start=False)
                snapshot = record['snapshot']
                task.created_at = snapshot.get('created_at') or task.created_at
                task.agent = snapshot.get('agent') or {}
                task.original_artifact = record.get('original_artifact')
                result = snapshot.get('result')
                if result and result.get('chinese_srt'):
                    task.result = TaskResult(**{**result,
                        'original_srt': Path(result['original_srt']) if result.get('original_srt') else None,
                        'chinese_srt': Path(result['chinese_srt'])})
                status = snapshot.get('status')
                if status == 'completed' and task.result:
                    task._set_status(TaskStatus.FINISHED, TaskStage.FINISHED)
                elif status == 'cancelled':
                    task._set_status(TaskStatus.CANCELLED, TaskStage.CANCELLED)
                else:
                    task._set_status(TaskStatus.NEEDS_ATTENTION, TaskStage.NEEDS_ATTENTION)
                task.progress.overall_progress = snapshot.get('overall_progress') or 0
                task.progress.total_segments = snapshot.get('total_segments') or 0
                task.progress.translated_count = snapshot.get('translated_count') or 0
                task.progress.detail = '应用重启，已恢复进度；点击继续处理' if status in {'running', 'paused', 'queued'} else (snapshot.get('stage_detail') or '')
            except (OSError, ValueError, KeyError, TypeError):
                logger.warning('Could not restore task record %s; original record retained', path.name)

    def create(
        self,
        file_path: Path,
        input_type: InputType,
        source_lang: str | None = None,
        glossary: dict[str, str] | None = None,
        asr_preset: str | None = None,
        asr_engine: str | None = None,
        asr_model: str | None = None,
        output_dir: Path | str | None = None,
        target_language: str = "zh",
        translation_profile: str | None = None,
        fallback_chain: list[str] | None = None,
        upload_id: str | None = None,
        workflow_mode: str | None = None,
        content_profile: str = "general",
        asr_policy: str | None = None,
        _task_id: str | None = None,
        _start: bool = True,
    ) -> ManagedTask:
        current_config = self.config.get()
        if glossary is None:
            glossary = copy.deepcopy(current_config.get("translation", {}).get("glossary", {}))
        configured_mode = current_config.get("workflow", {}).get("mode", "basic")
        effective_mode = normalize_workflow_mode(workflow_mode, default=normalize_workflow_mode(configured_mode))
        effective_content_profile = normalize_content_profile(content_profile)
        effective_output_dir = Path(output_dir) if output_dir else None
        effective_primary = None
        effective_fallback = []
        if current_config.get("translation", {}).get("enabled", True):
            profiles = current_config.get("llm", {}).get("profiles", {})
            if not isinstance(profiles, dict):
                profiles = {}
            configured_chain = current_config.get("llm", {}).get("fallback_chain", [])
            if not isinstance(configured_chain, list):
                configured_chain = []
            configured_chain = [str(item) for item in configured_chain if str(item) in profiles]
            configured_primary = str(current_config.get("translation", {}).get("primary_profile") or "")
            effective_primary = str(
                translation_profile
                or (configured_chain[0] if configured_chain else configured_primary)
                or DEEPSEEK_PROFILE_ID
            )
            if effective_primary not in profiles and _start:
                raise ValueError(f"翻译 Profile 不存在: {effective_primary}")
            primary_profile = profiles.get(effective_primary, {})
            primary_provider = str(
                primary_profile.get("provider") or primary_profile.get("api") or ""
            ).lower()
            if primary_provider not in REMOTE_PROVIDERS and _start:
                raise ValueError(f"当前统一 JSON 翻译链路不支持 Profile: {effective_primary}")
            requested_fallback = (
                list(fallback_chain)
                if fallback_chain is not None
                else [item for item in configured_chain if item != effective_primary]
            )
            requested_ids = [str(item) for item in requested_fallback]
            if effective_primary in requested_ids or len(requested_ids) != len(set(requested_ids)):
                raise ValueError("翻译链路不能包含重复 Profile")
            effective_fallback: list[str] = []
            for profile_id in requested_ids:
                if profile_id not in profiles and _start:
                    raise ValueError(f"Fallback Profile 不存在: {profile_id}")
                profile = profiles.get(profile_id, {})
                provider = str(profile.get("provider") or profile.get("api") or "").lower()
                if provider not in REMOTE_PROVIDERS and _start:
                    raise ValueError(f"当前统一 JSON 翻译链路不支持 Profile: {profile_id}")
                effective_fallback.append(profile_id)
        task_config_patch = workflow_config_patch(effective_mode)
        task_config_patch["content_profile"] = effective_content_profile
        task_config_patch["output_dir"] = str(effective_output_dir) if effective_output_dir else None
        task_config_patch["translation"].update(
            {
                "target_language": target_language,
                "primary_profile": effective_primary,
                "translation_profile": effective_primary,
                "fallback_chain": effective_fallback,
            }
        )
        task_config_patch["llm"]["fallback_chain"] = [effective_primary, *effective_fallback] if effective_primary else []
        task_config_patch["json_pipeline"]["profile_id"] = effective_primary
        if upload_id is not None:
            task_config_patch["upload_id"] = upload_id
        task = ManagedTask(
            _task_id or uuid.uuid4().hex,
            file_path,
            input_type,
            output_dir=effective_output_dir,
            target_language=target_language,
            translation_profile=effective_primary,
            fallback_chain=effective_fallback,
            workflow_mode=effective_mode,
            content_profile=effective_content_profile,
            config_snapshot=copy.deepcopy(task_config_patch),
            upload_id=upload_id,
        )
        task.progress.status = TaskStatus.RUNNING
        asr_policy_reason: str | None = asr_policy
        if input_type in {InputType.VIDEO, InputType.AUDIO}:
            asr_patch: dict[str, Any] = {}
            if asr_preset or asr_engine or asr_model:
                # 单任务请求只临时覆盖 ASR preset，不写入用户 config.json。
                asr_patch.update(asr_config_for_preset(asr_preset, engine=asr_engine, model=asr_model))
            else:
                automatic_asr, asr_policy_reason = _quality_first_asr_selection(
                    current_config,
                    input_type=input_type,
                    content_profile=effective_content_profile,
                    source_lang=source_lang,
                    asr_preset=asr_preset,
                    asr_engine=asr_engine,
                    asr_model=asr_model,
                )
                if automatic_asr:
                    asr_patch.update(automatic_asr)
            if source_lang:
                asr_patch["language"] = source_lang
            if asr_patch:
                task_config_patch["asr"] = asr_patch
        task.config_snapshot = copy.deepcopy(task_config_patch)
        task.request_options = {"source_lang": source_lang, "glossary": glossary,
            "asr_preset": asr_preset, "asr_engine": asr_engine, "asr_model": asr_model,
            "output_dir": str(effective_output_dir) if effective_output_dir else None,
            "target_language": target_language, "translation_profile": effective_primary,
            "fallback_chain": effective_fallback, "upload_id": upload_id,
            "workflow_mode": effective_mode, "content_profile": effective_content_profile,
            "asr_policy": asr_policy_reason}
        task._persist = self._save
        logger.info(
            "创建任务 %s：type=%s path=%s workflow=%s asr_preset=%s",
            task.task_id,
            input_type.value,
            file_path,
            effective_mode,
            task_config_patch.get("asr", {}).get("preset", "config-default"),
        )

        def runner() -> None:
            if upload_id and self.upload_store:
                self.upload_store.touch(upload_id, "running", task_id=task.task_id)
            while True:
                try:
                    service = TaskService(self.config, task_config_patch)
                    task.wait_if_paused()
                    if input_type == InputType.VIDEO:
                        task.result = service.run_video(file_path, glossary, task)
                    elif input_type == InputType.AUDIO:
                        task.result = service.run_audio(file_path, glossary, task)
                    else:
                        task.result = service.run_subtitle(file_path, source_lang, glossary, task)
                    task._set_status(TaskStatus.FINISHED, TaskStage.FINISHED)
                    task._append_message(
                        {
                            "type": "finished",
                            "data": {
                                "original_srt": str(task.result.original_srt) if task.result.original_srt else None,
                                "chinese_srt": str(task.result.chinese_srt),
                                "language": task.result.language,
                                "segment_count": task.result.segment_count,
                                "elapsed": task.result.elapsed,
                                "selected_asr_model": task.result.selected_asr_model,
                                "selected_translation_model": task.result.selected_translation_model,
                            },
                        }
                    )
                    if upload_id and self.upload_store:
                        self.upload_store.touch(upload_id, "finished", task_id=task.task_id)
                    logger.info(
                        "任务 %s 完成：segments=%s output=%s elapsed=%.2fs",
                        task.task_id,
                        task.result.segment_count,
                        task.result.chinese_srt,
                        task.result.elapsed,
                    )
                    self._save(task)
                    return
                except AgentNeedsAttention as exc:
                    task.on_agent_update(exc.summary)
                    task._set_status(TaskStatus.NEEDS_ATTENTION, TaskStage.NEEDS_ATTENTION)
                    task.progress.detail = str(exc)
                    task._append_message({"type": "needs_attention", "data": exc.summary})
                    self._save(task)
                    return
                except TranslationInterrupted:
                    if task.should_stop():
                        task._set_status(TaskStatus.CANCELLED, TaskStage.CANCELLED)
                        task._append_message({"type": "cancelled", "data": None})
                        logger.info("任务 %s 已取消", task.task_id)
                        if upload_id and self.upload_store:
                            self.upload_store.touch(upload_id, "cancelled", task_id=task.task_id)
                        self._save(task)
                        return
                    # A pause is a cooperative gate. If an older translation provider
                    # still raises for pause, wait and retry the same worker thread.
                    task.wait_if_paused()
                except Exception as exc:
                    if task.should_stop():
                        task._set_status(TaskStatus.CANCELLED, TaskStage.CANCELLED)
                        task._append_message({"type": "cancelled", "data": None})
                        if upload_id and self.upload_store:
                            self.upload_store.touch(upload_id, "cancelled", task_id=task.task_id)
                    else:
                        task._set_status(TaskStatus.FAILED, TaskStage.FAILED)
                        task.on_error(str(exc))
                        if upload_id and self.upload_store:
                            self.upload_store.touch(upload_id, "failed", task_id=task.task_id)
                    self._save(task)
                    return

        task.thread = threading.Thread(target=runner, name=f"task-{task.task_id}", daemon=True)
        task._runner = runner
        with self._lock:
            self._tasks[task.task_id] = task
        if _start and upload_id and self.upload_store and not self.upload_store.claim(upload_id, task.task_id):
            with self._lock:
                self._tasks.pop(task.task_id, None)
            raise RuntimeError("上传已被其他任务占用")
        if _start:
            self._save(task)
            task.thread.start()
        return task

    def get(self, task_id: str) -> ManagedTask | None:
        with self._lock:
            return self._tasks.get(task_id)

    def list(self) -> list[ManagedTask]:
        with self._lock:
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
            if task.thread.is_alive():
                return False
        with self._lock:
            if self._tasks.get(task_id) is task:
                del self._tasks[task_id]
                (self._store / f"{task_id}.json").unlink(missing_ok=True)
                return True
        return False
