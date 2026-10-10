from __future__ import annotations

from video_subtitle.utils.file_utils import atomic_write_text

import logging
import copy
import json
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
from video_subtitle.domain.models import TaskProgress, TaskResult
from video_subtitle.infra.model_assets import asr_config_for_preset, resolve_asr_preset
from video_subtitle.services.media_pipeline import TaskService
from video_subtitle.config.snapshot import TaskConfigSnapshot as _TaskConfigView
from video_subtitle.infra.errors import TranslationInterrupted, AgentNeedsAttention
from video_subtitle.services.upload_service import UploadStore
logger = logging.getLogger(__name__)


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
    workflow_mode: str = "direct"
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
                "created_at": self.created_at,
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
            self.agent = {**self.agent, **copy.deepcopy(summary)}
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
                task.created_at = snapshot.get('created_at') or path.stat().st_mtime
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
        _processing_snapshot: dict[str, Any] | None = None,
    ) -> ManagedTask:
        current_config = self.config.get()
        processing = copy.deepcopy(_processing_snapshot or {key: current_config.get(key, {})
                                      for key in ("translation", "asr", "paths")})
        for key in ("translation", "asr", "paths"):
            current_config[key] = copy.deepcopy(processing.get(key, {}))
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
        task_config_patch.update(copy.deepcopy(processing))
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
                task_config_patch["asr"] = {**task_config_patch.get("asr", {}), **asr_patch}
        task.config_snapshot = copy.deepcopy(task_config_patch)
        task.request_options = {"source_lang": source_lang, "glossary": glossary,
            "asr_preset": asr_preset, "asr_engine": asr_engine, "asr_model": asr_model,
            "output_dir": str(effective_output_dir) if effective_output_dir else None,
            "target_language": target_language, "translation_profile": effective_primary,
            "fallback_chain": effective_fallback, "upload_id": upload_id,
            "workflow_mode": effective_mode, "content_profile": effective_content_profile,
            "asr_policy": asr_policy_reason,
            "_processing_snapshot": {key: copy.deepcopy(task_config_patch.get(key, {}))
                                     for key in ("translation", "asr", "paths")}}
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
