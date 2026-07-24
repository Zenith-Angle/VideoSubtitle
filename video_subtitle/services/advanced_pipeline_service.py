from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import math
import re
from typing import Any, Mapping, Sequence

from video_subtitle.config.content_profiles import correction_instructions, translation_instructions
from video_subtitle.domain.models import SubtitleSegment
from video_subtitle.infra.completion_clients import CompletionClient, CompletionResponse, build_completion_client
from video_subtitle.infra.errors import ProviderUnavailableError


logger = logging.getLogger(__name__)

DOCUMENT_SCHEMA = "advanced-subtitle-v1"
INPUT_SCHEMA = "advanced-subtitle-tracks-v1"
_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.IGNORECASE | re.DOTALL)

_CORRECTION_SYSTEM_PROMPT = """You are the sole semantic decision maker for whole-film subtitle correction.
You receive three complete JSON subtitle documents produced independently from the same audio.
Compare all three tracks globally and return one complete corrected subtitle document.
You may merge, split, remove, add, rewrite, or retime cues whenever your judgment requires it.
Do not explain your reasoning. Return only one JSON object matching the requested schema.
The local application will not score, align, select, or semantically revise your result."""

_TRANSLATION_SYSTEM_PROMPT = """Translate the complete source subtitle document into natural Simplified Chinese subtitles.
Use whole-film context. Preserve meaning, tone, speaker agency, negation, and explicit wording.
You may adjust cue boundaries when needed for a complete and readable translation.
Do not explain your reasoning. Return only one complete JSON object matching the requested schema.
The local application will not batch, score, repair, or semantically revise your result."""


@dataclass(frozen=True, slots=True)
class AdvancedPipelineConfig:
    profile_id: str = "deepseek_flash"
    schema_version: str = DOCUMENT_SCHEMA
    timeout_seconds: float = 900.0
    max_tokens: int = 262_144
    thinking: str = "enabled"
    reasoning_effort: str = "max"
    correction_prompt: str = ""
    translation_prompt: str = ""

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any] | None) -> "AdvancedPipelineConfig":
        raw = value or {}
        return cls(
            profile_id=str(raw.get("profile_id") or "deepseek_flash"),
            schema_version=str(raw.get("schema_version") or DOCUMENT_SCHEMA),
            timeout_seconds=float(raw.get("timeout_seconds") or 900.0),
            max_tokens=int(raw.get("max_tokens") or 262_144),
            thinking=str(raw.get("thinking") or "enabled"),
            reasoning_effort=str(raw.get("reasoning_effort") or "max"),
            correction_prompt=str(raw.get("correction_prompt") or ""),
            translation_prompt=str(raw.get("translation_prompt") or ""),
        )


@dataclass(frozen=True, slots=True)
class AdvancedInputTrack:
    track_id: str
    preset: str
    provider: str
    model: str
    language: str
    document: dict[str, Any]


@dataclass(frozen=True, slots=True)
class AdvancedStageResult:
    document: dict[str, Any]
    segments: tuple[SubtitleSegment, ...]
    json_text: str
    provider: str
    model: str
    finish_reason: str


def _milliseconds(value: object, *, field: str, position: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"第 {position} 条字幕的 {field} 必须是数值")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0:
        raise ValueError(f"第 {position} 条字幕的 {field} 必须是有限非负数")
    return int(round(numeric))


def document_from_segments(
    segments: Sequence[SubtitleSegment],
    *,
    schema_version: str = DOCUMENT_SCHEMA,
) -> dict[str, Any]:
    if not segments:
        raise ValueError("字幕 JSON 不能没有 cues")
    cues = []
    for position, segment in enumerate(segments, start=1):
        text = str(segment.text or "").strip()
        if not text:
            raise ValueError(f"第 {position} 条字幕文本为空")
        start_ms = int(round(float(segment.start) * 1000))
        end_ms = int(round(float(segment.end) * 1000))
        if start_ms < 0 or end_ms <= start_ms:
            raise ValueError(f"第 {position} 条字幕时间范围无效")
        cues.append({"id": position, "start_ms": start_ms, "end_ms": end_ms, "text": text})
    return {"schema_version": schema_version, "cues": cues}


def parse_document(
    value: object,
    *,
    language: str,
    schema_version: str = DOCUMENT_SCHEMA,
) -> tuple[dict[str, Any], tuple[SubtitleSegment, ...]]:
    if not isinstance(value, dict):
        raise ValueError("模型返回的 JSON 根节点必须是对象")
    if value.get("schema_version") != schema_version:
        raise ValueError(f"模型返回的 schema_version 必须是 {schema_version}")
    raw_cues = value.get("cues")
    if not isinstance(raw_cues, list) or not raw_cues:
        raise ValueError("模型返回的 cues 必须是非空数组")

    cues: list[dict[str, Any]] = []
    segments: list[SubtitleSegment] = []
    for position, cue in enumerate(raw_cues, start=1):
        if not isinstance(cue, dict):
            raise ValueError(f"第 {position} 条字幕必须是对象")
        start_ms = _milliseconds(cue.get("start_ms"), field="start_ms", position=position)
        end_ms = _milliseconds(cue.get("end_ms"), field="end_ms", position=position)
        if end_ms <= start_ms:
            raise ValueError(f"第 {position} 条字幕的 end_ms 必须大于 start_ms")
        text = cue.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"第 {position} 条字幕的 text 必须是非空字符串")
        normalized_text = text.strip().replace("\r\n", "\n").replace("\r", "\n")
        cues.append(
            {"id": position, "start_ms": start_ms, "end_ms": end_ms, "text": normalized_text}
        )
        segments.append(
            SubtitleSegment(
                index=position,
                start=start_ms / 1000,
                end=end_ms / 1000,
                text=normalized_text,
                language=language,
            )
        )
    return {"schema_version": schema_version, "cues": cues}, tuple(segments)


def parse_document_text(
    text: str,
    *,
    language: str,
    schema_version: str = DOCUMENT_SCHEMA,
) -> tuple[dict[str, Any], tuple[SubtitleSegment, ...]]:
    content = str(text or "").strip()
    match = _FENCE_RE.match(content)
    if match:
        content = match.group(1).strip()
    try:
        value = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError(f"模型返回的内容不是有效 JSON：{exc.msg}") from exc
    return parse_document(value, language=language, schema_version=schema_version)


def document_json(document: Mapping[str, Any]) -> str:
    return json.dumps(document, ensure_ascii=False, indent=2) + "\n"


class AdvancedPipelineService:
    def __init__(
        self,
        config_manager: Any,
        config: Mapping[str, Any] | AdvancedPipelineConfig | None = None,
        completion_client: CompletionClient | None = None,
    ) -> None:
        self.config = (
            config if isinstance(config, AdvancedPipelineConfig) else AdvancedPipelineConfig.from_mapping(config)
        )
        self.warnings: list[str] = []
        if completion_client is not None:
            self.completion_client = completion_client
        else:
            effective = (
                config_manager.get()
                if not isinstance(config_manager, Mapping) and hasattr(config_manager, "get")
                else dict(config_manager or {})
            )
            effective = dict(effective) if isinstance(effective, Mapping) else {}
            llm = dict(effective.get("llm") or {})
            configured_chain = llm.get("fallback_chain")
            if not isinstance(configured_chain, list) or not configured_chain:
                llm["fallback_chain"] = [self.config.profile_id]
            effective["llm"] = llm
            self.completion_client = build_completion_client(effective, self.warnings)

    def ensure_available(self) -> None:
        clients = getattr(self.completion_client, "clients", None)
        if clients is not None and not clients:
            detail = "；".join(self.warnings[:2])
            suffix = f"：{detail}" if detail else ""
            raise ProviderUnavailableError(f"整片 JSON 管线的 completion profile 不可用{suffix}")

    def correct(
        self,
        tracks: Sequence[AdvancedInputTrack],
        *,
        language: str,
        content_profile: str,
        glossary: Mapping[str, str] | None = None,
        check_interrupt=None,
    ) -> AdvancedStageResult:
        if len(tracks) != 3:
            raise ValueError(f"进阶模式要求三份完整 ASR JSON，实际收到 {len(tracks)} 份")
        for track in tracks:
            cues = track.document.get("cues") if isinstance(track.document, dict) else None
            if not isinstance(cues, list) or not cues:
                raise ValueError(f"ASR 轨 {track.track_id} 的 JSON 为空")
        payload = {
            "schema_version": INPUT_SCHEMA,
            "task": "whole_film_subtitle_correction",
            "output_contract": {
                "schema_version": self.config.schema_version,
                "cues": [{"id": 1, "start_ms": 0, "end_ms": 1000, "text": "..."}],
                "note": "Return the complete cues array. IDs are renumbered locally in returned array order.",
            },
            "language": language,
            "glossary": dict(glossary or {}),
            "tracks": [
                {
                    "track_id": track.track_id,
                    "preset": track.preset,
                    "provider": track.provider,
                    "model": track.model,
                    "language": track.language,
                    "document": track.document,
                }
                for track in tracks
            ],
        }
        system_prompt = "\n\n".join(
            part
            for part in (
                _CORRECTION_SYSTEM_PROMPT,
                correction_instructions(content_profile),
                self.config.correction_prompt.strip(),
            )
            if part
        )
        return self._complete_document(
            "correction",
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            system_prompt=system_prompt,
            language=language,
            check_interrupt=check_interrupt,
        )

    def translate(
        self,
        source_document: Mapping[str, Any],
        *,
        content_profile: str,
        glossary: Mapping[str, str] | None = None,
        target_language: str = "zh",
        source_stage: str = "source",
        check_interrupt=None,
    ) -> AdvancedStageResult:
        payload = {
            "schema_version": INPUT_SCHEMA,
            "task": "whole_film_subtitle_translation",
            "target_language": target_language,
            "output_contract": {
                "schema_version": self.config.schema_version,
                "cues": [{"id": 1, "start_ms": 0, "end_ms": 1000, "text": "..."}],
                "note": "Return the complete cues array. IDs are renumbered locally in returned array order.",
            },
            "glossary": dict(glossary or {}),
            "source_stage": source_stage,
            "source_document": dict(source_document),
        }
        system_prompt = "\n\n".join(
            part
            for part in (
                _TRANSLATION_SYSTEM_PROMPT,
                translation_instructions(content_profile),
                self.config.translation_prompt.strip(),
            )
            if part
        )
        return self._complete_document(
            "translation",
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            system_prompt=system_prompt,
            language=target_language,
            check_interrupt=check_interrupt,
        )

    def _complete_document(
        self,
        stage: str,
        prompt: str,
        *,
        system_prompt: str,
        language: str,
        check_interrupt=None,
    ) -> AdvancedStageResult:
        self.ensure_available()
        if check_interrupt is not None:
            check_interrupt()
        response = self.completion_client.complete(
            prompt,
            system_prompt=system_prompt,
            check_interrupt=check_interrupt,
            timeout=self.config.timeout_seconds,
            max_tokens=self.config.max_tokens,
            response_format={"type": "json_object"},
            thinking=self.config.thinking,
            reasoning_effort=self.config.reasoning_effort,
        )
        if isinstance(response, str):
            response = CompletionResponse(response, getattr(self.completion_client, "name", "unknown"))
        document, segments = parse_document_text(
            response.text,
            language=language,
            schema_version=self.config.schema_version,
        )
        usage = response.raw.get("usage") if isinstance(response.raw, dict) else None
        safe_usage = {
            key: usage.get(key)
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")
            if isinstance(usage, dict) and isinstance(usage.get(key), (int, float))
        }
        logger.info(
            "advanced_completion stage=%s provider=%s model=%s input_chars=%s max_tokens=%s "
            "finish_reason=%s usage=%s",
            stage,
            response.provider,
            response.model,
            len(prompt),
            self.config.max_tokens,
            response.finish_reason or "unknown",
            json.dumps(safe_usage, sort_keys=True, separators=(",", ":")),
        )
        return AdvancedStageResult(
            document=document,
            segments=segments,
            json_text=document_json(document),
            provider=response.provider,
            model=response.model,
            finish_reason=response.finish_reason,
        )


JsonPipelineConfig = AdvancedPipelineConfig
JsonSubtitlePipelineService = AdvancedPipelineService


__all__ = [
    "AdvancedInputTrack",
    "AdvancedPipelineConfig",
    "AdvancedPipelineService",
    "AdvancedStageResult",
    "DOCUMENT_SCHEMA",
    "INPUT_SCHEMA",
    "JsonPipelineConfig",
    "JsonSubtitlePipelineService",
    "document_from_segments",
    "document_json",
    "parse_document",
    "parse_document_text",
]
