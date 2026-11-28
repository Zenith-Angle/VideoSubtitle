from __future__ import annotations

import logging
import copy
import hashlib
import inspect
import json
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from video_subtitle.config.manager import ConfigManager, REMOTE_PROVIDERS
from video_subtitle.config.content_profiles import normalize_content_profile
from video_subtitle.config.workflows import DEEPSEEK_PROFILE_ID, normalize_workflow_mode, workflow_config_patch
from video_subtitle.domain.enums import InputType, TaskStage, TaskStatus
from video_subtitle.domain.interfaces import TaskCallbacks
from video_subtitle.domain.models import SubtitleSegment, TaskProgress, TaskResult
from video_subtitle.infra.model_assets import asr_config_for_preset, resolve_asr_preset
from video_subtitle.services.advanced_pipeline_service import (
    AdvancedInputTrack,
    JsonSubtitlePipelineService,
    document_from_segments,
    document_json,
)
from video_subtitle.services.asr_service import ASRService
from video_subtitle.services.audio_service import AudioService
from video_subtitle.services.subtitle_service import SubtitleService
from video_subtitle.infra.errors import TranslationInterrupted
from video_subtitle.services.artifact_service import (
    FinalSubtitlePublisher,
    OutputLayout,
    OutputReservation,
    build_output_layout,
)
from video_subtitle.services.upload_service import UploadStore
from video_subtitle.utils.file_utils import (
    asr_candidate_srt_path,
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
    failed_stage: TaskStage | None = None
    retry_stage: TaskStage | None = None
    can_retry: bool = False
    attempt_generation: int = 0
    _retry_start: Callable[[], None] | None = field(default=None, repr=False, compare=False)
    _cleanup: Callable[[], None] | None = field(default=None, repr=False, compare=False)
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
            return {
                "task_id": self.task_id,
                "id": self.task_id,
                "file_path": str(self.file_path),
                "input_path": str(self.file_path),
                "name": self.file_path.name,
                "input_type": self.input_type.value,
                "status": "completed" if status == "finished" else ("queued" if status == "pending" else status),
                "stage": self.progress.stage.value,
                "failed_stage": self.failed_stage.value if self.failed_stage else None,
                "retry_stage": self.retry_stage.value if self.retry_stage else None,
                "can_retry": self.can_retry,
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
                "selected_asr_model": result.get("selected_asr_model") if result else None,
                "selected_translation_model": result.get("selected_translation_model") if result else None,
                "upload_id": self.upload_id,
                "result": result,
            }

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
        self._translation_config = _TaskConfigView(config, self.task_config_patch)
        self.workflow_mode = normalize_workflow_mode(
            self._translation_config.get().get("workflow", {}).get("mode"),
            default="basic",
        )
        self.content_profile = normalize_content_profile(self.task_config_patch.get("content_profile"))
        self.json_pipeline: JsonSubtitlePipelineService | None = None
        if self.workflow_mode == "advanced" or self._translation_enabled():
            pipeline_config = copy.deepcopy(
                self._translation_config.get().get("json_pipeline", {})
            )
            self.json_pipeline = JsonSubtitlePipelineService(
                self._translation_config,
                pipeline_config,
            )
        # Compatibility alias for integrations created during the advanced-only migration.
        self.advanced_pipeline = self.json_pipeline if self.workflow_mode == "advanced" else None
        self._selected_asr_identity: str | None = None
        self._selected_translation_identity: str | None = None
        self._output_layout: OutputLayout | None = None
        self._publisher = FinalSubtitlePublisher()
        self._retry_checkpoint: tuple[TaskStage, Callable[[TaskCallbacks], TaskResult], str | None] | None = None
        self._retained_audio_path: Path | None = None

    def _pipeline_semantic_fingerprint(self) -> str:
        root = self._translation_config.get()
        llm = root.get("llm", {}) if isinstance(root.get("llm"), dict) else {}
        profiles = llm.get("profiles", {}) if isinstance(llm.get("profiles"), dict) else {}
        chain = llm.get("fallback_chain", []) if isinstance(llm.get("fallback_chain"), list) else []
        semantic_profiles = []
        for profile_id in chain:
            profile = profiles.get(profile_id, {}) if isinstance(profiles.get(profile_id), dict) else {}
            semantic_profiles.append(
                {
                    "id": profile_id,
                    "provider": profile.get("provider") or profile.get("api"),
                    "model": profile.get("model_id") or profile.get("model"),
                    "base_url": profile.get("base_url"),
                    "system_prompt": profile.get("system_prompt"),
                    "thinking": profile.get("thinking"),
                    "reasoning_effort": profile.get("reasoning_effort"),
                }
            )
        pipeline = root.get("json_pipeline", {}) if isinstance(root.get("json_pipeline"), dict) else {}
        payload = {
            "chain": chain,
            "profiles": semantic_profiles,
            "correction_prompt": pipeline.get("correction_prompt"),
            "translation_prompt": pipeline.get("translation_prompt"),
        }
        return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()

    def _set_retry_checkpoint(
        self,
        stage: TaskStage,
        action: Callable[[TaskCallbacks], TaskResult],
        *,
        remote: bool,
    ) -> None:
        fingerprint = self._pipeline_semantic_fingerprint() if remote else None
        self._retry_checkpoint = (stage, action, fingerprint)

    @property
    def can_retry(self) -> bool:
        return self._retry_checkpoint is not None

    @property
    def retry_stage(self) -> TaskStage | None:
        return self._retry_checkpoint[0] if self._retry_checkpoint else None

    def _refresh_json_pipeline(self) -> None:
        pipeline_config = copy.deepcopy(self._translation_config.get().get("json_pipeline", {}))
        self.json_pipeline = JsonSubtitlePipelineService(self._translation_config, pipeline_config)
        self.advanced_pipeline = self.json_pipeline if self.workflow_mode == "advanced" else None
        self.json_pipeline.ensure_available()

    def prepare_retry(self) -> None:
        if self._retry_checkpoint is None:
            raise RuntimeError("当前失败阶段没有可恢复检查点")
        _, _, fingerprint = self._retry_checkpoint
        if fingerprint is not None:
            if self._pipeline_semantic_fingerprint() != fingerprint:
                raise RuntimeError("翻译服务语义配置已改变，请重新创建任务")
            self._refresh_json_pipeline()

    def retry(self, callbacks: TaskCallbacks) -> TaskResult:
        if self._retry_checkpoint is None:
            raise RuntimeError("当前失败阶段没有可恢复检查点")
        _, action, _ = self._retry_checkpoint
        result = action(callbacks)
        self._retry_checkpoint = None
        self.cleanup()
        return result

    def cleanup(self) -> None:
        retained = self._retained_audio_path
        self._retained_audio_path = None
        if retained is not None and not self.config.get().get("paths", {}).get("keep_temp_audio"):
            retained.unlink(missing_ok=True)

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

    def _advanced_enabled(self) -> bool:
        config = self._translation_config.get().get("json_pipeline", {})
        return self.workflow_mode == "advanced" and bool(config.get("correction_enabled"))

    def _advanced_asr_requests(self) -> list[tuple[str, dict[str, Any]]]:
        root = self._translation_config.get()
        configured_asr = {**root.get("asr", {}), **(self.asr_config_override or {})}
        primary = resolve_asr_preset(
            configured_asr.get("preset") or configured_asr.get("asr_preset"),
            engine=configured_asr.get("engine"),
            model=configured_asr.get("model"),
        ).name
        requested_language = str(configured_asr.get("language") or "auto")
        advanced = root.get("json_pipeline", {}) or {}
        templates = list(advanced.get("tracks") or [])
        requests: list[tuple[str, dict[str, Any]]] = []

        def add(track_id: str, preset: str, language: str) -> None:
            resolved = resolve_asr_preset(preset).name
            if len(requests) >= 3:
                return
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

        if len(requests) != 3:
            raise ValueError(f"进阶模式必须配置三条 ASR 轨，当前为 {len(requests)} 条")
        return requests

    def _run_advanced_asr(
        self,
        audio_path: Path,
        media_path: Path,
        callbacks: TaskCallbacks,
    ) -> tuple[list[AdvancedInputTrack], str, list[dict[str, str]]]:
        requests = self._advanced_asr_requests()
        tracks: list[AdvancedInputTrack] = []
        artifacts: list[dict[str, str]] = []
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
                layout = self._layout_for(media_path, callbacks)
                candidate_path = self._write_srt(
                    asr_candidate_srt_path(media_path, position, preset.name, output_dir=layout.run_dir),
                    segments,
                    translated=False,
                    role="asr_candidate",
                    selected_model=f"{track_id}:{preset.name}",
                    source_path=media_path,
                    callbacks=callbacks,
                )
                # The candidate SRT is the boundary artifact. Parse it exactly once,
                # then keep the resulting JSON document in memory for DeepSeek.
                parsed_segments = self.subtitle.parse_srt(candidate_path, language)
                document = document_from_segments(parsed_segments)
                candidate_json_path = self._write_text_artifact(
                    candidate_path.with_suffix(".json"),
                    document_json(document),
                    role="asr_candidate_json",
                    selected_model=f"{track_id}:{preset.name}",
                    source_path=media_path,
                    callbacks=callbacks,
                )
                artifacts.append(
                    {
                        "track_id": track_id,
                        "srt": str(candidate_path),
                        "json": str(candidate_json_path),
                    }
                )
                tracks.append(
                    AdvancedInputTrack(
                        track_id=track_id,
                        preset=preset.name,
                        provider=preset.provider,
                        model=preset.model_name,
                        language=language,
                        document=document,
                    )
                )
            except TranslationInterrupted:
                raise
            except Exception as exc:
                detail = str(exc).strip().replace("\n", " ")[:240]
                suffix = f"：{detail}" if detail else ""
                raise RuntimeError(
                    f"进阶模式 ASR 轨 {position}/3（{track_id}:{preset.name}）失败："
                    f"{type(exc).__name__}{suffix}"
                ) from exc
            finally:
                try:
                    self.asr.release_provider(override)
                except Exception as exc:
                    logger.warning(
                        "ASR 轨 %s 资源释放失败：%s",
                        track_id,
                        type(exc).__name__,
                    )

        if len(tracks) != 3:
            raise RuntimeError(f"进阶模式要求三份完整 ASR 结果，实际得到 {len(tracks)} 份")
        requested_language = str(
            (self.asr_config_override or {}).get("language")
            or self._translation_config.get().get("asr", {}).get("language")
            or "auto"
        )
        language = requested_language
        if language.strip().lower() in {"", "auto", "unknown"}:
            language = next(
                (track.language for track in tracks if track.language not in {"", "auto", "unknown"}),
                "auto",
            )
        self._selected_asr_identity = "advanced-json:" + ",".join(track.preset for track in tracks)
        callbacks.on_progress(43, 100, "三轨 ASR 与 JSON 准备完成")
        return tracks, language, artifacts

    def _run_advanced_from_audio(
        self,
        audio_path: Path,
        media_path: Path,
        input_type: str,
        glossary: dict[str, str] | None,
        callbacks: TaskCallbacks,
        started: float,
    ) -> TaskResult:
        if self.advanced_pipeline is None:
            raise RuntimeError("进阶 JSON 管线未初始化")
        tracks, language, candidate_artifacts = self._run_advanced_asr(
            audio_path,
            media_path,
            callbacks,
        )

        def finish_translation(corrected, corrected_json_path, original_path, translated, active_callbacks):
            self._set_retry_checkpoint(
                TaskStage.WRITING_TRANSLATED,
                lambda retry_callbacks: finish_translation(
                    corrected, corrected_json_path, original_path, translated, retry_callbacks
                ),
                remote=False,
            )
            layout = self._layout_for(media_path, active_callbacks)
            self._selected_translation_identity = translated.model or corrected.model
            target_path = self._final_output_target(media_path, input_type)
            staging_path = layout.run_dir / target_path.name
            translated_json_path = self._write_text_artifact(
                staging_path.with_name(f"{media_path.stem}_translated_{self.target_language}.json"),
                translated.json_text,
                role="advanced_translated_json",
                selected_model=translated.model,
                source_path=media_path,
                callbacks=active_callbacks,
            )
            active_callbacks.on_stage(TaskStage.WRITING_TRANSLATED, "正在写入最终中文字幕")
            staging_path = self._write_srt(
                staging_path,
                list(translated.segments),
                translated=False,
                role="translation",
                selected_model=translated.model,
                source_path=media_path,
                callbacks=active_callbacks,
            )
            output_path = self._publish_translation(staging_path, media_path, input_type, active_callbacks)
            active_callbacks.on_stage(TaskStage.FINISHED, "任务完成")
            active_callbacks.on_progress(
                100,
                100,
                "任务完成",
                {"translated_count": len(translated.segments), "total_segments": len(translated.segments)},
            )
            pipeline_summary = {
                "schema_version": self.advanced_pipeline.config.schema_version,
                "completion_requests": corrected.completion_requests + translated.completion_requests,
                "provider_attempts": corrected.provider_attempts + translated.provider_attempts,
                "candidates": candidate_artifacts,
                "correction": {
                    "provider": corrected.provider,
                    "model": corrected.model,
                    "finish_reason": corrected.finish_reason,
                    "json": str(corrected_json_path),
                    "srt": str(original_path),
                    "cue_count": len(corrected.segments),
                    "completion_requests": corrected.completion_requests,
                    "provider_attempts": corrected.provider_attempts,
                    "attempts": list(corrected.attempts),
                },
                "translation": {
                    "provider": translated.provider,
                    "model": translated.model,
                    "finish_reason": translated.finish_reason,
                    "json": str(translated_json_path),
                    "srt": str(output_path),
                    "cue_count": len(translated.segments),
                    "completion_requests": translated.completion_requests,
                    "provider_attempts": translated.provider_attempts,
                    "attempts": list(translated.attempts),
                },
            }
            self._retry_checkpoint = None
            return TaskResult(
                original_srt=original_path,
                chinese_srt=output_path,
                language=language,
                segment_count=len(translated.segments),
                elapsed=time.monotonic() - started,
                warnings=[],
                processing_summary={
                    "workflow_mode": self.workflow_mode,
                    "advanced_pipeline": pipeline_summary,
                    "artifact_manifest": pipeline_summary,
                    "selected_asr_model": self._selected_asr_model(),
                    "selected_translation_model": self._selected_translation_model(),
                },
                selected_asr_model=self._selected_asr_model(),
                selected_translation_model=self._selected_translation_model(),
            )

        def translate_corrected(corrected, corrected_json_path, original_path, active_callbacks):
            self._set_retry_checkpoint(
                TaskStage.TRANSLATING,
                lambda retry_callbacks: translate_corrected(
                    corrected, corrected_json_path, original_path, retry_callbacks
                ),
                remote=True,
            )
            self._pause_gate(active_callbacks)
            active_callbacks.on_stage(TaskStage.TRANSLATING, "正在进行整片 DeepSeek 翻译")
            active_callbacks.on_progress(60, 0, "正在提交完整校正 JSON")
            translated = self.advanced_pipeline.translate(
                corrected.document,
                content_profile=self.content_profile,
                glossary=glossary,
                target_language=self.target_language,
                source_stage="corrected",
                check_interrupt=lambda: self._pause_gate(active_callbacks),
            )
            return finish_translation(
                corrected, corrected_json_path, original_path, translated, active_callbacks
            )

        def write_corrected(corrected, active_callbacks):
            self._set_retry_checkpoint(
                TaskStage.WRITING_ORIGINAL,
                lambda retry_callbacks: write_corrected(corrected, retry_callbacks),
                remote=False,
            )
            layout = self._layout_for(media_path, active_callbacks)
            original_path = original_srt_path(media_path, language, output_dir=layout.run_dir)
            corrected_json_path = self._write_text_artifact(
                original_path.with_name(f"{media_path.stem}_corrected.json"),
                corrected.json_text,
                role="advanced_corrected_json",
                selected_model=corrected.model,
                source_path=media_path,
                callbacks=active_callbacks,
            )
            active_callbacks.on_stage(TaskStage.WRITING_ORIGINAL, "正在写入校正后的原文字幕")
            original_path = self._write_srt(
                original_path,
                list(corrected.segments),
                translated=False,
                role="advanced_corrected_srt",
                selected_model=corrected.model,
                source_path=media_path,
                callbacks=active_callbacks,
            )
            active_callbacks.on_progress(55, 100, f"整片校正完成：{len(corrected.segments)} 条字幕")
            return translate_corrected(corrected, corrected_json_path, original_path, active_callbacks)

        def correct_tracks(active_callbacks):
            self._set_retry_checkpoint(
                TaskStage.ASR_RECONCILING,
                correct_tracks,
                remote=True,
            )
            self._pause_gate(active_callbacks)
            active_callbacks.on_stage(TaskStage.ASR_RECONCILING, "正在进行分块 DeepSeek 校正")
            active_callbacks.on_progress(47, 0, "正在按服务容量提交三轨 ASR JSON")
            corrected = self.advanced_pipeline.correct(
                tracks,
                language=language,
                content_profile=self.content_profile,
                glossary=glossary,
                check_interrupt=lambda: self._pause_gate(active_callbacks),
            )
            return write_corrected(corrected, active_callbacks)

        return correct_tracks(callbacks)

    def run_video(
        self,
        video_path: Path,
        glossary: dict[str, str] | None,
        callbacks: TaskCallbacks,
    ) -> TaskResult:
        self._set_retry_checkpoint(
            TaskStage.EXTRACTING_AUDIO,
            lambda retry_callbacks: self.run_video(video_path, glossary, retry_callbacks),
            remote=False,
        )
        return self._run_media(video_path, "video", glossary, callbacks)

    def run_audio(
        self,
        audio_path: Path,
        glossary: dict[str, str] | None,
        callbacks: TaskCallbacks,
    ) -> TaskResult:
        self._set_retry_checkpoint(
            TaskStage.EXTRACTING_AUDIO,
            lambda retry_callbacks: self.run_audio(audio_path, glossary, retry_callbacks),
            remote=False,
        )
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
        if self.workflow_mode == "advanced":
            if not self._advanced_enabled() or self.advanced_pipeline is None:
                raise RuntimeError("进阶 JSON 管线未启用")
            # Validate the effective DeepSeek profile before spending time on three ASR runs.
            self.advanced_pipeline.ensure_available()
        elif self._translation_enabled():
            if self.json_pipeline is None:
                raise RuntimeError("整片 JSON 翻译管线未初始化")
            self.json_pipeline.ensure_available()
        callbacks.on_stage(TaskStage.EXTRACTING_AUDIO, "正在准备音频")
        audio_path = self._prepare_audio(media_path, input_type, callbacks)
        completed = False
        try:
            self._set_retry_checkpoint(
                TaskStage.TRANSCRIBING,
                lambda retry_callbacks: self._run_prepared_media(
                    audio_path,
                    media_path,
                    input_type,
                    glossary,
                    retry_callbacks,
                    started,
                ),
                remote=False,
            )
            result = self._run_prepared_media(
                audio_path,
                media_path,
                input_type,
                glossary,
                callbacks,
                started,
            )
            completed = True
            return result
        finally:
            if completed or callbacks.should_stop():
                self._retained_audio_path = None
            else:
                self._retained_audio_path = audio_path
            if (completed or callbacks.should_stop()) and not self.config.get().get("paths", {}).get("keep_temp_audio") and audio_path.exists():
                audio_path.unlink(missing_ok=True)

    def _run_prepared_media(
        self,
        audio_path: Path,
        media_path: Path,
        input_type: str,
        glossary: dict[str, str] | None,
        callbacks: TaskCallbacks,
        started: float,
    ) -> TaskResult:
        self._pause_gate(callbacks)
        if self.workflow_mode == "advanced":
            return self._run_advanced_from_audio(
                audio_path,
                media_path,
                input_type,
                glossary,
                callbacks,
                started,
            )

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
        language = segments[0].language if segments else "auto"
        segments = self._arrange_segments(segments)
        language = segments[0].language if segments else language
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
        return self._translate_basic_document(
            segments,
            media_path,
            input_type,
            language,
            glossary,
            callbacks,
            started,
            original_path,
        )

    def run_subtitle(
        self,
        subtitle_path: Path,
        source_lang: str | None,
        glossary: dict[str, str] | None,
        callbacks: TaskCallbacks,
    ) -> TaskResult:
        self._set_retry_checkpoint(
            TaskStage.POST_PROCESSING,
            lambda retry_callbacks: self.run_subtitle(
                subtitle_path, source_lang, glossary, retry_callbacks
            ),
            remote=False,
        )
        if self.workflow_mode == "advanced":
            raise ValueError("进阶模式要求视频或音频输入，以生成三份完整 ASR JSON")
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
        return self._translate_basic_document(
            segments,
            subtitle_path,
            "subtitle",
            language,
            glossary,
            callbacks,
            started,
            cleaned_path,
        )

    def _translate_basic_document(
        self,
        segments: list[SubtitleSegment],
        source_path: Path,
        input_type: str,
        source_lang: str,
        glossary: dict[str, str] | None,
        callbacks: TaskCallbacks,
        started: float,
        original_path: Path,
    ) -> TaskResult:
        selected_asr_model = self._selected_asr_model() if input_type in {"video", "audio"} else None
        source_document = document_from_segments(segments)
        original_json_path = self._write_text_artifact(
            original_path.with_suffix(".json"),
            document_json(source_document),
            role="basic_source_json",
            selected_model=selected_asr_model,
            source_path=source_path,
            callbacks=callbacks,
        )
        pipeline_summary: dict[str, Any] = {
            "mode": "basic",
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

        def finish_translation(translated, active_callbacks):
            self._set_retry_checkpoint(
                TaskStage.WRITING_TRANSLATED,
                lambda retry_callbacks: finish_translation(translated, retry_callbacks),
                remote=False,
            )
            self._selected_translation_identity = translated.model
            self._pause_gate(active_callbacks)
            layout = self._layout_for(source_path, active_callbacks)
            target_path = self._final_output_target(source_path, input_type)
            staging_path = layout.run_dir / target_path.name
            translated_json_path = self._write_text_artifact(
                staging_path.with_suffix(".json"),
                translated.json_text,
                role="basic_translated_json",
                selected_model=translated.model,
                source_path=source_path,
                callbacks=active_callbacks,
            )
            active_callbacks.on_stage(TaskStage.WRITING_TRANSLATED, "正在写入中文字幕")
            staging_path = self._write_srt(
                staging_path,
                list(translated.segments),
                translated=False,
                role="translation",
                selected_model=translated.model,
                source_path=source_path,
                callbacks=active_callbacks,
            )
            output_path = self._publish_translation(staging_path, source_path, input_type, active_callbacks)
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
            active_callbacks.on_stage(TaskStage.FINISHED, "任务完成")
            active_callbacks.on_progress(
                100,
                100,
                "任务完成",
                {"translated_count": len(translated.segments), "total_segments": len(translated.segments)},
            )
            self._retry_checkpoint = None
            return TaskResult(
                original_srt=original_path,
                chinese_srt=output_path,
                language=source_lang,
                segment_count=len(translated.segments),
                elapsed=time.monotonic() - started,
                warnings=[],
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

        def translate_document(active_callbacks):
            self._set_retry_checkpoint(TaskStage.TRANSLATING, translate_document, remote=True)
            active_callbacks.on_stage(TaskStage.TRANSLATING, "正在进行整片 DeepSeek 翻译")
            active_callbacks.on_progress(
                50,
                0,
                "正在提交字幕 JSON（按服务限制自动分段）",
                {"total_segments": len(segments)},
            )
            translated = self.json_pipeline.translate(
                source_document,
                content_profile=self.content_profile,
                glossary=glossary,
                target_language=self.target_language,
                source_stage="basic",
                check_interrupt=lambda: self._pause_gate(active_callbacks),
            )
            return finish_translation(translated, active_callbacks)

        return translate_document(callbacks)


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
        current_config = self.config.get()
        configured_mode = current_config.get("workflow", {}).get("mode", "basic")
        effective_mode = normalize_workflow_mode(workflow_mode, default=normalize_workflow_mode(configured_mode))
        effective_content_profile = normalize_content_profile(content_profile)
        effective_output_dir = Path(output_dir) if output_dir else None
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
        if effective_primary not in profiles:
            raise ValueError(f"翻译 Profile 不存在: {effective_primary}")
        primary_profile = profiles[effective_primary]
        primary_provider = str(
            primary_profile.get("provider") or primary_profile.get("api") or ""
        ).lower()
        if primary_provider not in REMOTE_PROVIDERS:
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
            if profile_id not in profiles:
                raise ValueError(f"Fallback Profile 不存在: {profile_id}")
            profile = profiles[profile_id]
            provider = str(profile.get("provider") or profile.get("api") or "").lower()
            if provider not in REMOTE_PROVIDERS:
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
        task_config_patch["llm"]["fallback_chain"] = [effective_primary, *effective_fallback]
        task_config_patch["json_pipeline"]["profile_id"] = effective_primary
        if upload_id is not None:
            task_config_patch["upload_id"] = upload_id
        task = ManagedTask(
            uuid.uuid4().hex,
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

        def runner(*, retrying: bool, generation: int) -> None:
            if upload_id and self.upload_store:
                self.upload_store.touch(upload_id, "running", task_id=task.task_id)
            while True:
                try:
                    task.wait_if_paused()
                    if retrying:
                        result = service.retry(task)
                    elif input_type == InputType.VIDEO:
                        result = service.run_video(file_path, glossary, task)
                    elif input_type == InputType.AUDIO:
                        result = service.run_audio(file_path, glossary, task)
                    else:
                        result = service.run_subtitle(file_path, source_lang, glossary, task)
                    with task._state_lock:
                        if generation != task.attempt_generation:
                            return
                        task.result = result
                        task.can_retry = False
                        task.retry_stage = None
                        task.failed_stage = None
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
                    if generation != task.attempt_generation:
                        return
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
                    if generation != task.attempt_generation:
                        return
                    if task.should_stop():
                        task._set_status(TaskStatus.CANCELLED, TaskStage.CANCELLED)
                        task._append_message({"type": "cancelled", "data": None})
                        if upload_id and self.upload_store:
                            self.upload_store.touch(upload_id, "cancelled", task_id=task.task_id)
                    else:
                        failed_stage = task.progress.stage
                        with task._state_lock:
                            task.failed_stage = failed_stage
                            task.retry_stage = service.retry_stage
                            task.can_retry = service.can_retry
                        task._set_status(TaskStatus.FAILED, TaskStage.FAILED)
                        task.on_error(str(exc))
                        if upload_id and self.upload_store:
                            self.upload_store.touch(upload_id, "failed", task_id=task.task_id)
                    return

        def start_worker(*, retrying: bool) -> None:
            generation = task.attempt_generation
            task.thread = threading.Thread(
                target=runner,
                kwargs={"retrying": retrying, "generation": generation},
                name=f"task-{task.task_id}-attempt-{generation}",
                daemon=True,
            )
            task.thread.start()

        task._retry_start = lambda: start_worker(retrying=True)
        task._cleanup = service.cleanup
        with self._lock:
            self._tasks[task.task_id] = task
        if upload_id and self.upload_store and not self.upload_store.claim(upload_id, task.task_id):
            with self._lock:
                self._tasks.pop(task.task_id, None)
            raise RuntimeError("上传已被其他任务占用")
        start_worker(retrying=False)
        return task

    def get(self, task_id: str) -> ManagedTask | None:
        with self._lock:
            return self._tasks.get(task_id)

    def list(self) -> list[ManagedTask]:
        with self._lock:
            return list(self._tasks.values())

    def retry(self, task_id: str) -> ManagedTask:
        with self._lock:
            task = self._tasks.get(task_id)
        if task is None:
            raise KeyError(task_id)
        previous_thread = task.thread
        observed_generation = task.attempt_generation
        if previous_thread and previous_thread.is_alive():
            previous_thread.join(timeout=1)
            if previous_thread.is_alive():
                raise RuntimeError("上一次任务线程尚未退出，请稍后重试")
        with self._lock:
            if self._tasks.get(task_id) is not task:
                raise KeyError(task_id)
            with task._state_lock:
                if task.attempt_generation != observed_generation or task.progress.status != TaskStatus.FAILED:
                    raise RuntimeError("任务状态已改变，无法重试")
                if not task.can_retry or task._retry_start is None:
                    raise RuntimeError("当前失败阶段无法重试")
                service = task._cleanup.__self__ if task._cleanup is not None else None
                if not isinstance(service, TaskService):
                    raise RuntimeError("任务恢复状态不可用")
                service.prepare_retry()
                task.attempt_generation += 1
                task.error = None
                task.result = None
                task.cancel_event.clear()
                task.pause_event.clear()
                task.failed_stage = None
                task.can_retry = False
                task.progress.status = TaskStatus.RUNNING
                task.progress.stage = task.retry_stage or TaskStage.PENDING
                task.progress.stage_progress = 0
                task.progress.detail = "正在从失败阶段重试"
                task._append_message(
                    {
                        "type": "retrying",
                        "data": {"stage": task.progress.stage.value, "attempt": task.attempt_generation},
                    }
                )
            task._retry_start()
        return task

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
                if task._cleanup is not None:
                    task._cleanup()
                return True
        return False
