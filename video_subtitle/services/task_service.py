from __future__ import annotations

import logging
import copy
import inspect
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from video_subtitle.config.manager import ConfigManager
from video_subtitle.config.content_profiles import normalize_content_profile
from video_subtitle.config.workflows import DEEPSEEK_PROFILE_ID, normalize_workflow_mode, workflow_config_patch
from video_subtitle.domain.enums import InputType, TaskStage, TaskStatus
from video_subtitle.domain.interfaces import TaskCallbacks
from video_subtitle.domain.models import SubtitleSegment, TaskProgress, TaskResult
from video_subtitle.infra.model_assets import asr_config_for_preset, resolve_asr_preset
from video_subtitle.services.asr_service import ASRService
from video_subtitle.services.asr_consensus_service import ASRConsensusService, ASRTrack
from video_subtitle.services.audio_service import AudioService
from video_subtitle.services.cache_service import apply_translations
from video_subtitle.services.subtitle_service import SubtitleService
from video_subtitle.services.subtitle_planning_service import SubtitlePlanningResult, SubtitlePlanningService
from video_subtitle.services.translation_service import TranslationInterrupted, TranslationService
from video_subtitle.services.artifact_service import OutputReservation
from video_subtitle.services.upload_service import UploadStore
from video_subtitle.utils.file_utils import (
    asr_candidate_srt_path,
    chinese_srt_path,
    content_sha256,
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


class _TaskConfigView:
    """Read-only config facade applying one task's immutable effective patch."""

    def __init__(self, base: ConfigManager, patch: dict[str, Any]):
        self._base = base
        self._patch = copy.deepcopy(patch)

    def get(self) -> dict[str, Any]:
        return _merge_config(copy.deepcopy(self._base.get()), self._patch)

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
    workflow_mode: str = "basic"
    content_profile: str = "general"
    config_snapshot: dict[str, Any] = field(default_factory=dict)
    upload_id: str | None = None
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
                "message": self.progress.detail or self.error,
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
                "selected_asr_model": result.get("selected_asr_model") if result else None,
                "selected_translation_model": result.get("selected_translation_model") if result else None,
                "upload_id": self.upload_id,
                "result": result,
            }

    def on_stage(self, stage: TaskStage, detail: str = "") -> None:
        self.wait_if_paused()
        with self._state_lock:
            self.progress.stage = stage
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
            return True


class TaskService:
    def __init__(self, config: ConfigManager, task_config_patch: dict[str, Any] | None = None):
        self.config = config
        self.task_config_patch = copy.deepcopy(task_config_patch or {})
        self.asr_config_override = self.task_config_patch.get("asr")
        translation_patch = self.task_config_patch.get("translation") or {}
        self.target_language = str(translation_patch.get("target_language") or "zh")
        self.output_dir = Path(self.task_config_patch["output_dir"]) if self.task_config_patch.get("output_dir") else None
        self.audio = AudioService(config)
        self.asr = ASRService(config)
        self.subtitle = SubtitleService()
        # TranslationService is kept source-compatible with older providers while
        # allowing the task-local immutable patch used by newer implementations.
        self._translation_config = _TaskConfigView(config, self.task_config_patch)
        self.workflow_mode = normalize_workflow_mode(
            self._translation_config.get().get("workflow", {}).get("mode"),
            default="basic",
        )
        self.content_profile = normalize_content_profile(self.task_config_patch.get("content_profile"))
        params = inspect.signature(TranslationService.__init__).parameters
        if "task_config_patch" in params:
            self.translation = TranslationService(self._translation_config, task_config_patch=self.task_config_patch)
        elif "config_snapshot" in params:
            self.translation = TranslationService(self._translation_config, config_snapshot=self.task_config_patch)
        else:
            self.translation = TranslationService(self._translation_config)
            setattr(self.translation, "task_config_patch", copy.deepcopy(self.task_config_patch))
        planning_config = copy.deepcopy(
            self._translation_config.get().get("translation", {}).get("subtitle_planning", {})
        )
        planning_config.setdefault("cache_dir", self._translation_config.cache_dir())
        self.subtitle_planner = SubtitlePlanningService(
            config=planning_config,
            config_manager=self._translation_config,
        )
        consensus_config = copy.deepcopy(
            self._translation_config.get().get("asr_consensus", {})
        )
        consensus_config.setdefault(
            "cache_dir",
            self._translation_config.cache_dir() / "asr_consensus",
        )
        self.asr_consensus = ASRConsensusService(
            completion_client=self.subtitle_planner.completion_client,
            config=consensus_config,
        )
        self._selected_asr_identity: str | None = None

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
        selected = getattr(self.translation, "selected_model", None)
        if selected:
            return str(selected)
        getter = getattr(self.translation, "selected_profile_model", None)
        return str(getter()) if getter and getter() else None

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

    def _plan_subtitles(
        self,
        stage: str,
        segments: list[SubtitleSegment],
        callbacks: TaskCallbacks,
    ):
        planning = self._translation_config.get().get("translation", {}).get("subtitle_planning", {})
        stage_enabled = planning.get("preprocess_enabled") if stage == "pre" else planning.get("postprocess_enabled")
        if not planning.get("enabled") or not stage_enabled:
            return SubtitlePlanningResult(
                list(segments),
                [],
                {"enabled": False, "stage": stage, "accepted": 0, "fallback_windows": 0},
            )

        label = "翻译前字幕规划" if stage == "pre" else "翻译后字幕整理"
        overall_start = 45 if stage == "pre" else 90
        overall_end = 47 if stage == "pre" else 92

        def report_planning_progress(completed: int, total: int) -> None:
            stage_pct = 100 if total == 0 else round(completed * 100 / total)
            overall = overall_start if total == 0 else round(
                overall_start + (overall_end - overall_start) * completed / total
            )
            callbacks.on_progress(
                overall,
                stage_pct,
                f"{label}：已处理 {completed}/{total} 个窗口",
                {"total_segments": len(segments)},
            )

        callbacks.on_stage(TaskStage.POST_PROCESSING, f"正在进行{label}")
        result = self.subtitle_planner.plan(
            stage,
            segments,
            check_interrupt=lambda: self._pause_gate(callbacks),
            progress_callback=report_planning_progress,
        )
        callbacks.on_progress(
            47 if stage == "pre" else 92,
            100,
            f"{label}完成：接受 {result.summary.get('accepted', 0)} 个窗口，"
            f"回退 {result.summary.get('fallback_windows', 0)} 个窗口",
            {"total_segments": len(result.segments)},
        )
        return result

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
        mode = str(
            self._translation_config.get().get("translation", {}).get("segmentation_mode", "conservative")
        ).lower()
        if mode == "basic":
            return self.subtitle.basic_segments(segments)
        if mode == "legacy":
            return self.subtitle.normalize_segments(segments)
        return self.subtitle.conservative_segments(segments)

    def _consensus_enabled(self) -> bool:
        config = self._translation_config.get().get("asr_consensus", {})
        return self.workflow_mode == "advanced" and bool(config.get("enabled"))

    def _asr_consensus_requests(self) -> list[tuple[str, dict[str, Any]]]:
        root = self._translation_config.get()
        configured_asr = {**root.get("asr", {}), **(self.asr_config_override or {})}
        primary = resolve_asr_preset(
            configured_asr.get("preset") or configured_asr.get("asr_preset"),
            engine=configured_asr.get("engine"),
            model=configured_asr.get("model"),
        ).name
        requested_language = str(configured_asr.get("language") or "auto")
        consensus = root.get("asr_consensus", {}) or {}
        templates = list(consensus.get("candidates") or [])
        requests: list[tuple[str, dict[str, Any]]] = []
        seen: set[tuple[str, str]] = set()

        def add(track_id: str, preset: str, language: str) -> None:
            resolved = resolve_asr_preset(preset).name
            key = (resolved, language)
            if key in seen or len(requests) >= 3:
                return
            seen.add(key)
            override: dict[str, Any] = asr_config_for_preset(resolved)
            override["language"] = language
            requests.append((track_id, override))

        for position, template in enumerate(templates, start=1):
            if not isinstance(template, dict):
                continue
            preset = primary if template.get("preset") == "$primary" else str(template.get("preset") or "")
            if not preset:
                continue
            language = requested_language if template.get("language") == "requested" else str(template.get("language") or requested_language)
            add(str(template.get("id") or f"track-{position}"), preset, language)

        # Complete a three-run request with distinct preset/language identities.
        # This matters when the primary itself duplicates one configured challenger.
        for preset in ("sensevoice-optimized", "large-v3-turbo", "whisperx-silero-optimized"):
            add(f"fallback-{preset}", preset, requested_language)
        if not requests:
            add("primary", primary, requested_language)
        return requests

    def _run_asr_consensus(
        self,
        audio_path: Path,
        media_path: Path,
        callbacks: TaskCallbacks,
    ) -> tuple[list[SubtitleSegment], str, list[str], dict[str, Any]]:
        requests = self._asr_consensus_requests()
        tracks: list[ASRTrack] = []
        warnings: list[str] = []
        artifact_paths: list[str] = []
        total = len(requests)

        for position, (track_id, override) in enumerate(requests, start=1):
            preset = resolve_asr_preset(override.get("preset"))
            callbacks.on_stage(
                TaskStage.TRANSCRIBING,
                f"正在运行 ASR 候选 {position}/{total}：{preset.label}",
            )

            def report(pct: int, detail: str, extra: dict | None = None) -> None:
                self._pause_gate(callbacks)
                combined = round(((position - 1) * 100 + pct) / max(1, total))
                overall = round(15 + 28 * combined / 100)
                callbacks.on_progress(
                    overall,
                    combined,
                    f"ASR {position}/{total}：{detail}",
                    extra,
                )

            try:
                transcript = self.asr.transcribe_transcript(
                    audio_path,
                    report,
                    asr_config_override=override,
                )
                language = str(transcript.language or override.get("language") or "auto")
                segments = [
                    SubtitleSegment(
                        index=index,
                        start=item.start,
                        end=item.end,
                        text=item.text,
                        language=language,
                    )
                    for index, item in enumerate(transcript.segments, start=1)
                    if item.text.strip()
                ]
                candidate_path = self._write_srt(
                    asr_candidate_srt_path(media_path, position, preset.name, output_dir=self.output_dir),
                    segments,
                    translated=False,
                    role="asr_candidate",
                    selected_model=f"{track_id}:{preset.name}",
                    source_path=media_path,
                    callbacks=callbacks,
                )
                artifact_paths.append(str(candidate_path))
                tracks.append(
                    ASRTrack(
                        preset=preset.name,
                        provider=preset.provider,
                        model=preset.model_name,
                        segments=tuple(segments),
                        config_identity={
                            "request": copy.deepcopy(override),
                            "provider_metadata": copy.deepcopy(transcript.metadata),
                            "implementation": "ASRService.transcribe_transcript/v1",
                        },
                        language=language,
                        track_id=track_id,
                    )
                )
            except TranslationInterrupted:
                raise
            except Exception as exc:
                warnings.append(f"ASR 候选 {track_id} 失败：{type(exc).__name__}")
                tracks.append(
                    ASRTrack(
                        preset=preset.name,
                        provider=preset.provider,
                        model=preset.model_name,
                        segments=(),
                        config_identity={"request": copy.deepcopy(override)},
                        language=str(override.get("language") or "auto"),
                        error=type(exc).__name__,
                        track_id=track_id,
                    )
                )
            finally:
                try:
                    self.asr.release_provider(override)
                except Exception as exc:
                    warnings.append(f"ASR 候选 {track_id} 资源释放失败：{type(exc).__name__}")

        self._pause_gate(callbacks)
        callbacks.on_stage(TaskStage.ASR_RECONCILING, "正在校验并融合 ASR 候选")
        callbacks.on_progress(43, 0, "正在计算音频内容指纹")
        fingerprint = content_sha256(audio_path)
        requested_language = str((self.asr_config_override or {}).get("language") or self._translation_config.get().get("asr", {}).get("language") or "auto")
        consensus_language = requested_language
        if consensus_language.strip().lower() in {"", "auto", "unknown"}:
            primary_track = next((track for track in tracks if track.track_id == "primary"), None)
            consensus_language = str(
                getattr(primary_track, "language", None)
                or next((track.language for track in tracks if track.language not in {"", "auto", "unknown"}), "auto")
            )

        def report_consensus(completed: int, count: int) -> None:
            pct = 100 if count == 0 else round(completed * 100 / count)
            callbacks.on_progress(
                round(43 + 4 * pct / 100),
                pct,
                f"ASR 全片校正：{completed}/{count} 次请求",
            )

        result = self.asr_consensus.consensus(
            tracks,
            anchor_id="primary",
            language=consensus_language,
            media_fingerprint=fingerprint,
            check_interrupt=lambda: self._pause_gate(callbacks),
            progress_callback=report_consensus,
            content_profile=self.content_profile,
        )
        selected_track_id = str(result.summary.get("anchor_track_id") or "")
        selected_track = next((track for track in tracks if track.track_id == selected_track_id), None)
        language = str(getattr(selected_track, "language", None) or requested_language)
        schema = str(self._translation_config.get().get("asr_consensus", {}).get("schema_version") or "asr-consensus-v2")
        selected_preset = str(getattr(selected_track, "preset", None) or "unknown")
        self._selected_asr_identity = f"{schema}:{selected_preset}"
        segments = [
            SubtitleSegment(
                index=index,
                start=item.start,
                end=item.end,
                text=item.text,
                language=language,
            )
            for index, item in enumerate(result.segments, start=1)
        ]
        summary = copy.deepcopy(result.summary)
        summary.update(
            {
                "schema": schema,
                "media_fingerprint": fingerprint,
                "candidate_artifacts": artifact_paths,
                "selected_preset": selected_preset,
            }
        )
        callbacks.on_progress(47, 100, f"ASR 共识完成：保留 {len(segments)} 条字幕")
        return segments, language, [*warnings, *result.warnings], summary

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
        callbacks.on_stage(TaskStage.EXTRACTING_AUDIO, "正在准备音频")
        audio_path = self._prepare_audio(media_path, input_type, callbacks)
        try:
            self._pause_gate(callbacks)
            consensus_summary: dict[str, Any] | None = None
            if self._consensus_enabled():
                segments, language, consensus_warnings, consensus_summary = self._run_asr_consensus(
                    audio_path,
                    media_path,
                    callbacks,
                )
                pre_plan = SubtitlePlanningResult(
                    segments=list(segments),
                    warnings=consensus_warnings,
                    summary={
                        "enabled": False,
                        "stage": "pre",
                        "reason": "asr_consensus",
                        "accepted": 0,
                        "fallback_windows": 0,
                    },
                )
            else:
                callbacks.on_stage(TaskStage.TRANSCRIBING, "正在识别对白")

                def report_asr_progress(pct: int, detail: str, extra: dict | None = None) -> None:
                    self._pause_gate(callbacks)
                    callbacks.on_progress(45, pct, detail, extra)

                segments = self.asr.transcribe(
                    audio_path,
                    report_asr_progress,
                    asr_config_override=self.asr_config_override,
                )
                self._pause_gate(callbacks)
                pre_plan = self._plan_subtitles("pre", segments, callbacks)
                language = pre_plan.segments[0].language if pre_plan.segments else "auto"
            segments = self._arrange_segments(pre_plan.segments)
            language = segments[0].language if segments else language
            original_path = original_srt_path(media_path, language, output_dir=self.output_dir)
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
            result = self._translate_and_write(
                segments,
                media_path,
                input_type,
                language,
                glossary,
                callbacks,
                started,
                original_path,
                planning_warnings=pre_plan.warnings,
                planning_summary={"pre": pre_plan.summary},
                asr_consensus_summary=consensus_summary,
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
        self._pause_gate(callbacks)
        callbacks.on_stage(TaskStage.POST_PROCESSING, "正在解析并整理字幕文件")
        segments = self.subtitle.parse_srt(subtitle_path, source_lang)
        original_count = len(segments)
        pre_plan = self._plan_subtitles("pre", segments, callbacks)
        segments = self._arrange_segments(pre_plan.segments)
        language = segments[0].language if segments else source_lang or "auto"
        output_base = Path(self.output_dir) if self.output_dir else subtitle_path.parent
        cleaned_path = output_base / f"{normalize_subtitle_stem(subtitle_path.stem)}{language_suffix(language)}.srt"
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
        return self._translate_and_write(
            segments,
            subtitle_path,
            "subtitle",
            language,
            glossary,
            callbacks,
            started,
            cleaned_path,
            planning_warnings=pre_plan.warnings,
            planning_summary={"pre": pre_plan.summary},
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
        planning_warnings: list[str] | None = None,
        planning_summary: dict[str, Any] | None = None,
        asr_consensus_summary: dict[str, Any] | None = None,
    ) -> TaskResult:
        warnings = list(dict.fromkeys(planning_warnings or []))
        summary = copy.deepcopy(planning_summary or {})
        selected_asr_model = self._selected_asr_model() if input_type in {"video", "audio"} else None
        selected_translation_model = self._selected_translation_model()
        self._pause_gate(callbacks)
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
                warnings=warnings,
                processing_summary={
                    "workflow_mode": self.workflow_mode,
                    "subtitle_planning": summary,
                    **({"asr_consensus": copy.deepcopy(asr_consensus_summary)} if asr_consensus_summary is not None else {}),
                    "selected_asr_model": selected_asr_model,
                    "selected_translation_model": selected_translation_model,
                },
                selected_asr_model=selected_asr_model,
                selected_translation_model=selected_translation_model,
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
        if len(translations) != len(segments):
            raise RuntimeError("中文字幕条数与原字幕条数不一致")
        selected_translation_model = self._selected_translation_model()
        apply_translations(segments, translations)
        post_plan = self._plan_subtitles("post", segments, callbacks)
        segments = post_plan.segments
        self._pause_gate(callbacks)
        warnings = list(dict.fromkeys([*warnings, *post_plan.warnings]))
        summary["post"] = post_plan.summary
        callbacks.on_stage(TaskStage.WRITING_TRANSLATED, "正在写入中文字幕")
        output_path = chinese_srt_path(
            source_path,
            input_type,
            output_dir=self.output_dir,
            target_language=self.target_language,
        )
        output_path = self._write_srt(
            output_path,
            segments,
            translated=True,
            role="translation",
            selected_model=self._selected_translation_model(),
            source_path=source_path,
            callbacks=callbacks,
        )
        self.translation.checkpoints.clear(source_path)
        callbacks.on_stage(TaskStage.FINISHED, "任务完成")
        callbacks.on_progress(100, 100, "任务完成", {"translated_count": len(segments), "total_segments": len(segments)})
        return TaskResult(
            original_srt=original_path,
            chinese_srt=output_path,
            language=source_lang,
            segment_count=len(segments),
            elapsed=time.monotonic() - started,
            warnings=warnings,
            processing_summary={
                "workflow_mode": self.workflow_mode,
                "subtitle_planning": summary,
                **({"asr_consensus": copy.deepcopy(asr_consensus_summary)} if asr_consensus_summary is not None else {}),
                "selected_asr_model": selected_asr_model,
                "selected_translation_model": selected_translation_model,
            },
            selected_asr_model=selected_asr_model,
            selected_translation_model=selected_translation_model,
        )


class TaskRegistry:
    def __init__(self, config: ConfigManager, upload_store: UploadStore | None = None):
        self.config = config
        self.upload_store = upload_store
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
        output_dir: Path | str | None = None,
        target_language: str = "zh",
        translation_profile: str | None = None,
        fallback_chain: list[str] | None = None,
        upload_id: str | None = None,
        workflow_mode: str | None = None,
        content_profile: str = "general",
    ) -> ManagedTask:
        configured_mode = self.config.get().get("workflow", {}).get("mode", "basic")
        effective_mode = normalize_workflow_mode(workflow_mode, default=normalize_workflow_mode(configured_mode))
        effective_content_profile = normalize_content_profile(content_profile)
        effective_output_dir = Path(output_dir) if output_dir else None
        task_config_patch = workflow_config_patch(effective_mode)
        task_config_patch["content_profile"] = effective_content_profile
        task_config_patch["output_dir"] = str(effective_output_dir) if effective_output_dir else None
        task_config_patch["translation"]["target_language"] = target_language
        if upload_id is not None:
            task_config_patch["upload_id"] = upload_id
        task = ManagedTask(
            uuid.uuid4().hex,
            file_path,
            input_type,
            output_dir=effective_output_dir,
            target_language=target_language,
            translation_profile=DEEPSEEK_PROFILE_ID,
            fallback_chain=[],
            workflow_mode=effective_mode,
            content_profile=effective_content_profile,
            config_snapshot=copy.deepcopy(task_config_patch),
            upload_id=upload_id,
        )
        task.progress.status = TaskStatus.RUNNING
        if input_type in {InputType.VIDEO, InputType.AUDIO}:
            asr_patch: dict[str, Any] = {}
            if asr_preset or asr_engine or asr_model:
                # 单任务请求只临时覆盖 ASR preset，不写入用户 config.json。
                asr_patch.update(asr_config_for_preset(asr_preset, engine=asr_engine, model=asr_model))
            if source_lang:
                asr_patch["language"] = source_lang
            if asr_patch:
                task_config_patch["asr"] = asr_patch
        task.config_snapshot = copy.deepcopy(task_config_patch)
        service = TaskService(self.config, task_config_patch)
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
                    return
                except TranslationInterrupted:
                    if task.should_stop():
                        task._set_status(TaskStatus.CANCELLED, TaskStage.CANCELLED)
                        task._append_message({"type": "cancelled", "data": None})
                        logger.info("任务 %s 已取消", task.task_id)
                        if upload_id and self.upload_store:
                            self.upload_store.touch(upload_id, "cancelled", task_id=task.task_id)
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
                    return

        task.thread = threading.Thread(target=runner, name=f"task-{task.task_id}", daemon=True)
        with self._lock:
            self._tasks[task.task_id] = task
        if upload_id and self.upload_store and not self.upload_store.claim(upload_id, task.task_id):
            with self._lock:
                self._tasks.pop(task.task_id, None)
            raise RuntimeError("上传已被其他任务占用")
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
                return True
        return False
