from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any
import uuid

from video_subtitle.config.manager import ConfigManager
from video_subtitle.infra.completion_clients import CompletionClient
from video_subtitle.services.advanced_pipeline_service import (
    AdvancedPipelineConfig,
    AdvancedPipelineService,
    document_json,
    parse_document,
)
from video_subtitle.services.artifact_service import FinalSubtitlePublisher, build_output_layout
from video_subtitle.services.subtitle_service import SubtitleService
from video_subtitle.utils.file_utils import atomic_write_text


_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
_LANGUAGE_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$")


@dataclass(frozen=True, slots=True)
class PostprocessResult:
    task_id: str
    source_json: str
    source_sha256: str
    source_unchanged: bool
    translated_json: str
    translated_srt: str
    published_srt: str
    cue_count: int
    first_start_ms: int
    last_end_ms: int
    provider: str
    model: str
    completion_requests: int
    provider_attempts: int
    attempts: tuple[dict[str, str], ...]
    corrected_json: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _fingerprint(path: Path) -> tuple[str, int, int]:
    payload = path.read_bytes()
    stat = path.stat()
    return hashlib.sha256(payload).hexdigest(), len(payload), stat.st_mtime_ns


def _validated_token(value: str, *, label: str, pattern: re.Pattern[str]) -> str:
    token = str(value or "").strip()
    if not pattern.fullmatch(token):
        raise ValueError(f"{label} 只能包含字母、数字、下划线和连字符")
    return token


def _same_path(left: Path, right: Path) -> bool:
    if os.path.normcase(str(left.resolve(strict=False))) == os.path.normcase(str(right.resolve(strict=False))):
        return True
    try:
        return left.exists() and right.exists() and left.samefile(right)
    except OSError:
        return False


def _prepare_output_paths(
    media_path: Path,
    source_json: Path,
    *,
    task_id: str,
    target_language: str,
) -> tuple[Any, Path, Path, Path, Path, Path]:
    layout = build_output_layout(media_path, task_id=task_id)
    runs_root = (layout.publish_dir.parent / "runs").resolve(strict=False)
    run_dir = layout.run_dir.resolve(strict=False)
    if run_dir == runs_root or not run_dir.is_relative_to(runs_root):
        raise ValueError("恢复任务输出目录越过了受控运行目录")

    translated_json = (run_dir / f"{media_path.stem}_translated_{target_language}.json").resolve(strict=False)
    translated_srt = (run_dir / f"{media_path.stem}.srt").resolve(strict=False)
    summary_path = (run_dir / f"{media_path.stem}_postprocess_summary.json").resolve(strict=False)
    corrected_json = (run_dir / f"{media_path.stem}_corrected.json").resolve(strict=False)
    outputs = (translated_json, translated_srt, summary_path, corrected_json)
    if any(path.parent != run_dir for path in outputs):
        raise ValueError("恢复任务产物路径越过了受控运行目录")

    target_path = media_path.with_suffix(".srt").resolve(strict=False)
    protected = (source_json, media_path, target_path)
    if _same_path(target_path, media_path) or any(
        _same_path(output, protected_path) for output in outputs for protected_path in protected
    ):
        raise ValueError("恢复任务的输出路径与输入或最终字幕路径冲突")
    return layout, translated_json, translated_srt, summary_path, target_path, corrected_json


def reprocess_translation_from_json(
    config: ConfigManager,
    *,
    source_json: Path,
    media_path: Path,
    profile_id: str,
    content_profile: str = "general",
    target_language: str = "zh",
    source_language: str = "ja",
    task_id: str | None = None,
    completion_client: CompletionClient | None = None,
) -> PostprocessResult:
    source_json = source_json.resolve(strict=True)
    media_path = media_path.resolve(strict=True)
    if not source_json.is_file() or not media_path.is_file():
        raise ValueError("恢复后处理要求有效的字幕 JSON 和媒体文件")
    if source_json.suffix.lower() != ".json":
        raise ValueError("恢复后处理的字幕输入必须是 JSON 文件")

    resolved_task_id = _validated_token(
        task_id or f"postprocess-{uuid.uuid4().hex}",
        label="task_id",
        pattern=_RUN_ID_RE,
    )
    target_language = _validated_token(
        target_language,
        label="target_language",
        pattern=_LANGUAGE_TOKEN_RE,
    )
    layout, translated_json, translated_srt, summary_path, target_path, corrected_json = _prepare_output_paths(
        media_path,
        source_json,
        task_id=resolved_task_id,
        target_language=target_language,
    )

    source_sha256, source_size, source_mtime_ns = _fingerprint(source_json)
    raw_document = json.loads(source_json.read_text(encoding="utf-8"))
    source_document, _ = parse_document(raw_document, language=source_language)

    effective = config.get()
    profiles = effective.get("llm", {}).get("profiles", {})
    if profile_id not in profiles:
        raise ValueError(f"翻译 Profile 不存在: {profile_id}")
    effective["llm"]["fallback_chain"] = [profile_id]
    pipeline_mapping = dict(effective.get("json_pipeline") or {})
    pipeline_mapping["profile_id"] = profile_id
    service = AdvancedPipelineService(
        effective,
        AdvancedPipelineConfig.from_mapping(pipeline_mapping),
        completion_client=completion_client,
    )
    glossary = effective.get("translation", {}).get("glossary", {})
    corrected = service.correct(
        source_document, language=source_language, content_profile=content_profile, glossary=glossary,
    )
    layout.ensure()
    atomic_write_text(corrected_json, corrected.json_text)
    translated = service.translate(
        corrected.document,
        content_profile=content_profile,
        target_language=target_language,
        source_stage="corrected",
        glossary=glossary,
    )

    layout.ensure()
    atomic_write_text(translated_json, translated.json_text)
    SubtitleService().write_srt(translated_srt, list(translated.segments), translated=False)

    current_sha256, current_size, current_mtime_ns = _fingerprint(source_json)
    source_unchanged = (
        current_sha256 == source_sha256
        and current_size == source_size
        and current_mtime_ns == source_mtime_ns
    )
    if not source_unchanged:
        raise RuntimeError("恢复后处理期间源 ASR JSON 发生变化，已停止发布")

    published = FinalSubtitlePublisher(layout.publish_dir).publish(
        translated_srt,
        source_path=media_path,
        target_path=target_path,
        task_id=resolved_task_id,
    )
    result = PostprocessResult(
        task_id=resolved_task_id,
        source_json=str(source_json),
        source_sha256=source_sha256,
        source_unchanged=source_unchanged,
        translated_json=str(translated_json),
        translated_srt=str(translated_srt),
        published_srt=str(published),
        cue_count=len(translated.segments),
        first_start_ms=translated.document["cues"][0]["start_ms"],
        last_end_ms=translated.document["cues"][-1]["end_ms"],
        provider=translated.provider,
        model=translated.model,
        completion_requests=corrected.completion_requests + translated.completion_requests,
        provider_attempts=corrected.provider_attempts + translated.provider_attempts,
        attempts=corrected.attempts + translated.attempts,
        corrected_json=str(corrected_json),
    )
    atomic_write_text(summary_path, json.dumps(result.to_dict(), ensure_ascii=False, indent=2) + "\n")
    return result


__all__ = ["PostprocessResult", "reprocess_translation_from_json"]
