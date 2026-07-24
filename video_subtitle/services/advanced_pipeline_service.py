from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import math
import re
from typing import Any, Callable, Mapping, Sequence

from video_subtitle.config.content_profiles import correction_instructions, translation_instructions
from video_subtitle.domain.models import SubtitleSegment
from video_subtitle.infra.completion_clients import (
    CompletionClient,
    CompletionResponse,
    CompletionValidationError,
    build_completion_client,
)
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

_CHUNK_TRANSLATION_SYSTEM_PROMPT = """Translate the core subtitle cues into natural Simplified Chinese.
The context_before and context_after arrays are read-only context. Do not return them.
Return exactly the core cues in the same order. Keep every id, start_ms, and end_ms unchanged.
Change only the text field. Do not add, remove, merge, split, reorder, or retime cues.
Return only one JSON object matching the output contract. Do not explain your reasoning."""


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
    completion_requests: int = 1
    provider_attempts: int = 1
    attempts: tuple[dict[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class _TranslationChunk:
    start: int
    end: int
    context_size: int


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
        effective = (
            config_manager.get()
            if not isinstance(config_manager, Mapping) and hasattr(config_manager, "get")
            else dict(config_manager or {})
        )
        effective = dict(effective) if isinstance(effective, Mapping) else {}
        llm = dict(effective.get("llm") or {})
        configured_chain = llm.get("fallback_chain")
        if not isinstance(configured_chain, list) or not configured_chain:
            configured_chain = [self.config.profile_id]
            llm["fallback_chain"] = configured_chain
        effective["llm"] = llm
        profiles = llm.get("profiles") if isinstance(llm.get("profiles"), Mapping) else {}
        active_profiles = [profiles.get(name) for name in configured_chain if isinstance(profiles.get(name), Mapping)]
        cue_limits = [int(profile.get("max_cues_per_request")) for profile in active_profiles if int(profile.get("max_cues_per_request") or 0) > 0]
        char_limits = [int(profile.get("max_request_chars")) for profile in active_profiles if int(profile.get("max_request_chars") or 0) > 0]
        self.max_cues_per_request = min(cue_limits) if cue_limits else 0
        self.max_request_chars = min(char_limits) if char_limits else 0
        if completion_client is not None:
            self.completion_client = completion_client
        else:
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
        serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        if self.max_request_chars and self._request_chars(system_prompt, serialized) > self.max_request_chars:
            raise ProviderUnavailableError(
                "三轨整片校正请求超过当前翻译服务的字符上限；请切换基础模式，或在服务高级设置中提高单次请求字符"
            )
        return self._complete_document(
            "correction",
            serialized,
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
        if self.max_cues_per_request and self.max_request_chars:
            return self._translate_chunked(
                source_document,
                content_profile=content_profile,
                glossary=glossary,
                target_language=target_language,
                source_stage=source_stage,
                check_interrupt=check_interrupt,
            )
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

    @staticmethod
    def _request_chars(system_prompt: str, prompt: str) -> int:
        return len(system_prompt) + len(prompt)

    def _chunk_system_prompt(self, content_profile: str) -> str:
        return "\n\n".join(
            part
            for part in (
                translation_instructions(content_profile),
                self.config.translation_prompt.strip(),
                _CHUNK_TRANSLATION_SYSTEM_PROMPT,
            )
            if part
        )

    def _chunk_payload(
        self,
        cues: Sequence[Mapping[str, Any]],
        chunk: _TranslationChunk,
        *,
        chunk_index: int,
        chunk_count: int,
        glossary: Mapping[str, str],
        target_language: str,
        source_stage: str,
    ) -> dict[str, Any]:
        core = [dict(cue) for cue in cues[chunk.start:chunk.end]]
        context_before = [dict(cue) for cue in cues[max(0, chunk.start - chunk.context_size):chunk.start]]
        context_after = [dict(cue) for cue in cues[chunk.end:min(len(cues), chunk.end + chunk.context_size)]]
        return {
            "schema_version": INPUT_SCHEMA,
            "task": "subtitle_translation_chunk",
            "target_language": target_language,
            "source_stage": source_stage,
            "chunk": {"index": chunk_index, "count": chunk_count},
            "output_contract": {
                "schema_version": self.config.schema_version,
                "rule": "Return exactly the core cues. Preserve id, order, start_ms, and end_ms; change only text.",
            },
            "glossary": dict(glossary),
            "context_before": context_before,
            "core_document": {"schema_version": self.config.schema_version, "cues": core},
            "context_after": context_after,
        }

    def _plan_translation_chunks(
        self,
        cues: Sequence[Mapping[str, Any]],
        *,
        system_prompt: str,
        glossary: Mapping[str, str],
        target_language: str,
        source_stage: str,
    ) -> list[_TranslationChunk]:
        initial = [
            _TranslationChunk(start, min(len(cues), start + self.max_cues_per_request), 3)
            for start in range(0, len(cues), self.max_cues_per_request)
        ]

        def fit(chunk: _TranslationChunk) -> list[_TranslationChunk]:
            prompt = json.dumps(
                self._chunk_payload(
                    cues,
                    chunk,
                    chunk_index=999_999,
                    chunk_count=999_999,
                    glossary=glossary,
                    target_language=target_language,
                    source_stage=source_stage,
                ),
                ensure_ascii=False,
                separators=(",", ":"),
            )
            if self._request_chars(system_prompt, prompt) <= self.max_request_chars:
                return [chunk]
            if chunk.end - chunk.start > 1:
                midpoint = chunk.start + (chunk.end - chunk.start) // 2
                return fit(_TranslationChunk(chunk.start, midpoint, 3)) + fit(
                    _TranslationChunk(midpoint, chunk.end, 3)
                )
            if chunk.context_size > 0:
                return fit(_TranslationChunk(chunk.start, chunk.end, chunk.context_size - 1))
            raise ProviderUnavailableError(
                f"第 {chunk.start + 1} 条字幕连同提示词超过当前翻译服务的单次请求字符上限"
            )

        planned: list[_TranslationChunk] = []
        for chunk in initial:
            planned.extend(fit(chunk))
        return planned

    def _validate_chunk_response(
        self,
        response: CompletionResponse,
        expected_cues: Sequence[Mapping[str, Any]],
        *,
        language: str,
    ) -> tuple[dict[str, Any], tuple[SubtitleSegment, ...]]:
        content = str(response.text or "").strip()
        match = _FENCE_RE.match(content)
        if match:
            content = match.group(1).strip()
        try:
            value = json.loads(content)
        except json.JSONDecodeError as exc:
            raise CompletionValidationError(f"模型返回的内容不是有效 JSON：{exc.msg}") from exc
        if isinstance(value, list):
            raw_cues = value
        elif isinstance(value, dict):
            if "schema_version" in value and value.get("schema_version") != self.config.schema_version:
                raise CompletionValidationError(
                    f"模型返回的 schema_version 必须是 {self.config.schema_version}"
                )
            raw_cues = value.get("cues")
        else:
            raise CompletionValidationError("模型返回的 JSON 根节点必须是对象或 cues 数组")
        if not isinstance(raw_cues, list) or len(raw_cues) != len(expected_cues):
            raise CompletionValidationError("模型返回的 cues 数量与当前字幕块不一致")
        normalized: list[dict[str, Any]] = []
        for position, (raw, expected) in enumerate(zip(raw_cues, expected_cues, strict=True), start=1):
            if not isinstance(raw, dict):
                raise CompletionValidationError(f"第 {position} 条字幕必须是对象")
            for field in ("id", "start_ms", "end_ms"):
                if isinstance(raw.get(field), bool) or raw.get(field) != expected.get(field):
                    raise CompletionValidationError(f"模型修改了第 {position} 条字幕的 {field}")
            text = raw.get("text")
            if not isinstance(text, str) or not text.strip():
                raise CompletionValidationError(f"第 {position} 条字幕的 text 必须是非空字符串")
            normalized.append(
                {
                    "id": expected["id"],
                    "start_ms": expected["start_ms"],
                    "end_ms": expected["end_ms"],
                    "text": text.strip().replace("\r\n", "\n").replace("\r", "\n"),
                }
            )
        document = {"schema_version": self.config.schema_version, "cues": normalized}
        return parse_document(document, language=language, schema_version=self.config.schema_version)

    def _translate_chunked(
        self,
        source_document: Mapping[str, Any],
        *,
        content_profile: str,
        glossary: Mapping[str, str] | None,
        target_language: str,
        source_stage: str,
        check_interrupt=None,
    ) -> AdvancedStageResult:
        source_cues = source_document.get("cues") if isinstance(source_document, Mapping) else None
        if not isinstance(source_cues, list) or not source_cues:
            raise ValueError("字幕 JSON 不能没有 cues")
        system_prompt = self._chunk_system_prompt(content_profile)
        selected_glossary = dict(glossary or {})
        chunks = self._plan_translation_chunks(
            source_cues,
            system_prompt=system_prompt,
            glossary=selected_glossary,
            target_language=target_language,
            source_stage=source_stage,
        )
        results: list[AdvancedStageResult] = []
        for index, chunk in enumerate(chunks, start=1):
            payload = self._chunk_payload(
                source_cues,
                chunk,
                chunk_index=index,
                chunk_count=len(chunks),
                glossary=selected_glossary,
                target_language=target_language,
                source_stage=source_stage,
            )
            prompt = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
            expected = [dict(cue) for cue in source_cues[chunk.start:chunk.end]]
            results.append(
                self._complete_with_validator(
                    "translation",
                    prompt,
                    system_prompt=system_prompt,
                    language=target_language,
                    validator=lambda response, expected=expected: self._validate_chunk_response(
                        response, expected, language=target_language
                    ),
                    attempt_context=f"translation chunk {index}/{len(chunks)}",
                    check_interrupt=check_interrupt,
                )
            )
        merged = {
            "schema_version": self.config.schema_version,
            "cues": [cue for result in results for cue in result.document["cues"]],
        }
        document, segments = parse_document(
            merged,
            language=target_language,
            schema_version=self.config.schema_version,
        )
        providers = list(dict.fromkeys(result.provider for result in results))
        models = list(dict.fromkeys(result.model for result in results))
        reasons = list(dict.fromkeys(result.finish_reason for result in results))
        return AdvancedStageResult(
            document=document,
            segments=segments,
            json_text=document_json(document),
            provider=providers[0] if len(providers) == 1 else "mixed",
            model=models[0] if len(models) == 1 else ",".join(models),
            finish_reason=reasons[0] if len(reasons) == 1 else ",".join(reasons),
            completion_requests=sum(result.completion_requests for result in results),
            provider_attempts=sum(result.provider_attempts for result in results),
            attempts=tuple(attempt for result in results for attempt in result.attempts),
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
        def validate(response: CompletionResponse):
            try:
                return parse_document_text(
                    response.text,
                    language=language,
                    schema_version=self.config.schema_version,
                )
            except ValueError as exc:
                raise CompletionValidationError(str(exc)) from exc

        return self._complete_with_validator(
            stage,
            prompt,
            system_prompt=system_prompt,
            language=language,
            validator=validate,
            attempt_context=stage,
            check_interrupt=check_interrupt,
        )

    def _complete_with_validator(
        self,
        stage: str,
        prompt: str,
        *,
        system_prompt: str,
        language: str,
        validator: Callable[[CompletionResponse], tuple[dict[str, Any], tuple[SubtitleSegment, ...]]],
        attempt_context: str,
        check_interrupt=None,
    ) -> AdvancedStageResult:
        self.ensure_available()
        if check_interrupt is not None:
            check_interrupt()
        validated: dict[str, tuple[dict[str, Any], tuple[SubtitleSegment, ...]]] = {}

        def capture(response: CompletionResponse):
            result = validator(response)
            validated["result"] = result
            return result

        complete_validated = getattr(self.completion_client, "complete_validated", None)
        options = {
            "system_prompt": system_prompt,
            "check_interrupt": check_interrupt,
            # Provider-specific settings live on each Profile. The legacy global
            # json_pipeline values no longer override every fallback candidate.
            "timeout": None,
            "max_tokens": None,
            "response_format": {"type": "json_object"},
            "thinking": None,
            "reasoning_effort": None,
        }
        if callable(complete_validated):
            response = complete_validated(
                prompt,
                validator=capture,
                attempt_context=attempt_context,
                **options,
            )
        else:
            response = self.completion_client.complete(prompt, **options)
        if isinstance(response, str):
            response = CompletionResponse(response, getattr(self.completion_client, "name", "unknown"))
        if "result" not in validated:
            capture(response)
        document, segments = validated["result"]
        usage = response.raw.get("usage") if isinstance(response.raw, dict) else None
        safe_usage = {
            key: usage.get(key)
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")
            if isinstance(usage, dict) and isinstance(usage.get(key), (int, float))
        }
        logger.info(
            "advanced_completion stage=%s provider=%s model=%s input_chars=%s "
            "finish_reason=%s usage=%s context=%s",
            stage,
            response.provider,
            response.model,
            len(prompt),
            response.finish_reason or "unknown",
            json.dumps(safe_usage, sort_keys=True, separators=(",", ":")),
            attempt_context,
        )
        raw_attempts = list(getattr(self.completion_client, "last_attempts", []) or [])
        attempts = tuple(
            {
                "profile_id": str(getattr(attempt, "profile_id", "") or ""),
                "provider": str(getattr(attempt, "provider", "") or ""),
                "model": str(getattr(attempt, "model", "") or ""),
                "status": "ok" if bool(getattr(attempt, "ok", False)) else "failed",
                "category": str(getattr(attempt, "category", "") or ""),
                "context": str(getattr(attempt, "context", attempt_context) or attempt_context),
            }
            for attempt in raw_attempts
        )
        if not attempts:
            attempts = (
                {
                    "profile_id": str(getattr(self.completion_client, "profile_id", "") or ""),
                    "provider": response.provider,
                    "model": response.model,
                    "status": "ok",
                    "category": "",
                    "context": attempt_context,
                },
            )
        return AdvancedStageResult(
            document=document,
            segments=segments,
            json_text=document_json(document),
            provider=response.provider,
            model=response.model,
            finish_reason=response.finish_reason,
            completion_requests=1,
            provider_attempts=len(attempts),
            attempts=attempts,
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
