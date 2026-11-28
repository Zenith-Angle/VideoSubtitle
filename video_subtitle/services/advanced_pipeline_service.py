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
CUE_COLUMNS = ("id", "start_ms", "end_ms", "text")
_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.IGNORECASE | re.DOTALL)
_RESIDUAL_TARGET_RE = re.compile(r"[\u3040-\u30ff\uac00-\ud7af]")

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
Input cues are compact arrays in cue_columns order: id, start_ms, end_ms, text.
The context_before and context_after arrays are read-only context. Do not return them.
Return exactly the core cues in the same order. Keep every id, start_ms, and end_ms unchanged.
Change only the text field. Do not add, remove, merge, split, reorder, or retime cues.
Return only one JSON object shaped as {"texts":["translated text", ...]}.
The texts array must contain exactly one non-empty string per core cue. Do not explain your reasoning."""

_CHUNK_CORRECTION_SYSTEM_PROMPT = """Correct one time window from three ASR subtitle tracks.
Input cues are compact arrays in cue_columns order: id, start_ms, end_ms, text.
Use all three tracks as evidence, but return exactly the output_cues manifest in the same order.
Keep every output_cues id, start_ms, and end_ms unchanged. Change only text.
The context_before and context_after arrays are read-only context. Do not return them.
Do not add, remove, merge, split, reorder, or retime cues.
Return only one JSON object shaped as {"texts":["corrected text", ...]}.
The texts array must contain exactly one non-empty string per output cue."""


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


@dataclass(frozen=True, slots=True)
class _CorrectionChunk:
    start: int
    end: int
    start_ms: int | None
    end_ms: int | None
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
    return json.dumps(document, ensure_ascii=False, separators=(",", ":")) + "\n"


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
        output_limits = [int(profile.get("max_output_tokens")) for profile in active_profiles if int(profile.get("max_output_tokens") or 0) > 0]
        self.max_cues_per_request = min(cue_limits) if cue_limits else 0
        self.max_request_chars = min(char_limits) if char_limits else 0
        self.max_output_tokens = min(output_limits) if output_limits else 0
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
        estimated_output_tokens = self._estimated_output_tokens(
            max(
                (track.document.get("cues", []) for track in tracks),
                key=len,
            )
        )
        # Configured remote profiles always use the strict chunk contract. Besides
        # making large inputs bounded, this prevents providers from duplicating or
        # dropping cues even when the whole document happens to be small.
        if self.max_cues_per_request and self.max_request_chars:
            return self._correct_chunked(
                tracks,
                language=language,
                content_profile=content_profile,
                glossary=glossary,
                check_interrupt=check_interrupt,
            )
        if (
            (self.max_request_chars and self._request_chars(system_prompt, serialized) > self.max_request_chars)
            or (self.max_output_tokens and estimated_output_tokens > self._output_token_budget())
        ):
            return self._correct_chunked(
                tracks,
                language=language,
                content_profile=content_profile,
                glossary=glossary,
                check_interrupt=check_interrupt,
            )
        try:
            return self._complete_document(
                "correction",
                serialized,
                system_prompt=system_prompt,
                language=language,
                check_interrupt=check_interrupt,
            )
        except ProviderUnavailableError as exc:
            if not self._should_split_provider_failure(exc):
                raise
            return self._correct_chunked(
                tracks,
                language=language,
                content_profile=content_profile,
                glossary=glossary,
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
            translated = self._translate_chunked(
                source_document,
                content_profile=content_profile,
                glossary=glossary,
                target_language=target_language,
                source_stage=source_stage,
                check_interrupt=check_interrupt,
            )
            return self._repair_translation_residuals(
                translated,
                content_profile=content_profile,
                glossary=glossary,
                target_language=target_language,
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
        translated = self._complete_document(
            "translation",
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            system_prompt=system_prompt,
            language=target_language,
            check_interrupt=check_interrupt,
        )
        return self._repair_translation_residuals(
            translated,
            content_profile=content_profile,
            glossary=glossary,
            target_language=target_language,
            check_interrupt=check_interrupt,
        )

    @staticmethod
    def _request_chars(system_prompt: str, prompt: str) -> int:
        return len(system_prompt) + len(prompt)

    def _output_token_budget(self) -> int:
        # Reasoning-capable providers may count hidden reasoning against the same
        # completion budget, so keep the planned visible payload deliberately small.
        return max(1, int(self.max_output_tokens * 0.25)) if self.max_output_tokens else 0

    @staticmethod
    def _should_split_provider_failure(exc: ProviderUnavailableError) -> bool:
        message = str(exc).lower()
        return any(
            marker in message
            for marker in (
                "finish_reason=length",
                "max_tokens",
                "done_reason=length",
                "请求超时",
                "timeout",
                "texts 数量与当前字幕块不一致",
                "cues 数量与当前字幕块不一致",
                "不是有效 json",
            )
        )

    @staticmethod
    def _estimated_output_tokens(cues: Sequence[Mapping[str, Any]]) -> int:
        return sum(len(str(cue.get("text") or "")) + 24 for cue in cues)

    @staticmethod
    def _cue_rows(cues: Sequence[Mapping[str, Any]]) -> list[list[Any]]:
        return [
            [cue.get("id"), cue.get("start_ms"), cue.get("end_ms"), cue.get("text")]
            for cue in cues
        ]

    @staticmethod
    def _estimated_row_output_tokens(rows: Sequence[Sequence[Any]]) -> int:
        return sum(len(str(row[3] if len(row) > 3 else "")) + 24 for row in rows)

    @staticmethod
    def _cue_midpoint(cue: Mapping[str, Any]) -> int:
        return (int(cue.get("start_ms") or 0) + int(cue.get("end_ms") or 0)) // 2

    @staticmethod
    def _split_text(text: str, limit: int) -> list[str]:
        if len(text) <= limit:
            return [text]
        parts: list[str] = []
        remaining = text
        punctuation = re.compile(r"[。！？!?；;，,、\s]")
        while len(remaining) > limit:
            candidate = remaining[:limit]
            boundary = max((match.end() for match in punctuation.finditer(candidate)), default=0)
            if boundary < max(1, limit // 2):
                boundary = limit
            parts.append(remaining[:boundary].strip() or remaining[:boundary])
            remaining = remaining[boundary:]
        if remaining:
            parts.append(remaining.strip() or remaining)
        return [part for part in parts if part]

    def _split_oversized_cues(
        self,
        cues: Sequence[Mapping[str, Any]],
        *,
        text_limit: int,
    ) -> list[dict[str, Any]]:
        normalized: list[dict[str, Any]] = []
        for cue in cues:
            text = str(cue.get("text") or "").strip()
            parts = self._split_text(text, text_limit)
            start_ms = int(cue.get("start_ms") or 0)
            end_ms = int(cue.get("end_ms") or 0)
            duration = max(1, end_ms - start_ms)
            for index, part in enumerate(parts):
                if len(parts) <= duration:
                    part_start = start_ms + duration * index // len(parts)
                    part_end = start_ms + duration * (index + 1) // len(parts)
                    part_end = max(part_start + 1, part_end)
                else:
                    # Pathological millisecond cues retain their source interval;
                    # later planning uses stable list order as a secondary key.
                    part_start, part_end = start_ms, end_ms
                normalized.append(
                    {
                        "id": len(normalized) + 1,
                        "start_ms": part_start,
                        "end_ms": part_end,
                        "text": part,
                    }
                )
        return normalized

    def _correction_system_prompt(self, content_profile: str) -> str:
        return "\n\n".join(
            part
            for part in (
                correction_instructions(content_profile),
                self.config.correction_prompt.strip(),
                _CHUNK_CORRECTION_SYSTEM_PROMPT,
            )
            if part
        )

    def _correction_track_payload(
        self,
        track: AdvancedInputTrack,
        cues: Sequence[Mapping[str, Any]],
        chunk: _CorrectionChunk,
    ) -> dict[str, Any]:
        indexed = list(enumerate(cues))
        core = [
            (index, cue)
            for index, cue in indexed
            if (chunk.start_ms is None or self._cue_midpoint(cue) >= chunk.start_ms)
            and (chunk.end_ms is None or self._cue_midpoint(cue) < chunk.end_ms)
        ]
        if core:
            first, last = core[0][0], core[-1][0] + 1
        else:
            first = next(
                (index for index, cue in indexed if chunk.end_ms is not None and self._cue_midpoint(cue) >= chunk.end_ms),
                len(cues),
            )
            last = first
        return {
            "track_id": track.track_id,
            "preset": track.preset,
            "cue_columns": list(CUE_COLUMNS),
            "core_cues": self._cue_rows([cue for _, cue in core]),
            "context_before": self._cue_rows(cues[max(0, first - chunk.context_size):first]),
            "context_after": self._cue_rows(cues[last:last + chunk.context_size]),
        }

    def _correction_payload(
        self,
        tracks: Sequence[AdvancedInputTrack],
        cue_sets: Sequence[Sequence[Mapping[str, Any]]],
        chunk: _CorrectionChunk,
        *,
        chunk_index: int,
        chunk_count: int,
        language: str,
        glossary: Mapping[str, str],
    ) -> dict[str, Any]:
        anchor = max(cue_sets, key=len)
        return {
            "schema_version": INPUT_SCHEMA,
            "task": "subtitle_correction_chunk",
            "language": language,
            "chunk": {
                "index": chunk_index,
                "count": chunk_count,
                "core_start_ms": chunk.start_ms,
                "core_end_ms": chunk.end_ms,
            },
            "output_contract": {
                "schema_version": self.config.schema_version,
                "format": {"texts": ["corrected text for each output cue"]},
                "rule": "Return exactly one non-empty text string per output_cues row, in the same order.",
            },
            "glossary": dict(glossary),
            "cue_columns": list(CUE_COLUMNS),
            "output_cues": self._cue_rows(anchor[chunk.start:chunk.end]),
            "core_tracks": [
                self._correction_track_payload(track, cues, chunk)
                for track, cues in zip(tracks, cue_sets, strict=True)
            ],
        }

    def _plan_correction_chunks(
        self,
        tracks: Sequence[AdvancedInputTrack],
        cue_sets: Sequence[Sequence[Mapping[str, Any]]],
        *,
        system_prompt: str,
        language: str,
        glossary: Mapping[str, str],
    ) -> list[_CorrectionChunk]:
        anchor = max(cue_sets, key=len)
        if not anchor:
            raise ValueError("三轨校正没有可用字幕")
        midpoints = [self._cue_midpoint(cue) for cue in anchor]
        chunks: list[_CorrectionChunk] = []
        start = 0
        max_cues = self.max_cues_per_request or len(anchor)
        while start < len(anchor):
            upper = min(len(anchor), start + max_cues)
            selected: _CorrectionChunk | None = None
            for context_size in range(3, -1, -1):
                for end in range(upper, start, -1):
                    start_ms = None if start == 0 else (midpoints[start - 1] + midpoints[start]) // 2
                    end_ms = None if end == len(anchor) else (midpoints[end - 1] + midpoints[end]) // 2
                    candidate = _CorrectionChunk(start, end, start_ms, end_ms, context_size)
                    payload = self._correction_payload(
                        tracks,
                        cue_sets,
                        candidate,
                        chunk_index=999_999,
                        chunk_count=999_999,
                        language=language,
                        glossary=glossary,
                    )
                    prompt = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
                    core_rows = self._cue_rows(anchor[candidate.start:candidate.end])
                    chars_fit = not self.max_request_chars or self._request_chars(system_prompt, prompt) <= self.max_request_chars
                    output_fit = not self.max_output_tokens or self._estimated_row_output_tokens(core_rows) <= self._output_token_budget()
                    if chars_fit and output_fit:
                        selected = candidate
                        break
                if selected is not None:
                    break
            if selected is None:
                raise ProviderUnavailableError(
                    "单条三轨字幕连同固定提示词超过服务容量；请提高单次请求字符或最大输出 Tokens"
                )
            chunks.append(selected)
            start = selected.end
        return chunks

    def _correct_chunked(
        self,
        tracks: Sequence[AdvancedInputTrack],
        *,
        language: str,
        content_profile: str,
        glossary: Mapping[str, str] | None,
        check_interrupt=None,
    ) -> AdvancedStageResult:
        system_prompt = self._correction_system_prompt(content_profile)
        selected_glossary = dict(glossary or {})
        if self.max_request_chars:
            fixed_payload = self._correction_payload(
                tracks,
                [() for _ in tracks],
                _CorrectionChunk(0, 0, None, None, 0),
                chunk_index=1,
                chunk_count=1,
                language=language,
                glossary=selected_glossary,
            )
            fixed_prompt = json.dumps(fixed_payload, ensure_ascii=False, separators=(",", ":"))
            if self._request_chars(system_prompt, fixed_prompt) >= self.max_request_chars:
                raise ProviderUnavailableError("校正提示词或术语表本身超过单次请求字符上限")
        char_text_limit = (
            max(1, (self.max_request_chars - len(system_prompt) - 1_200) // 6)
            if self.max_request_chars
            else 100_000
        )
        output_text_limit = (
            max(1, self._output_token_budget() - 24)
            if self.max_output_tokens
            else 100_000
        )
        text_limit = min(char_text_limit, output_text_limit)
        cue_sets = [
            self._split_oversized_cues(track.document["cues"], text_limit=text_limit)
            for track in tracks
        ]
        chunks = self._plan_correction_chunks(
            tracks,
            cue_sets,
            system_prompt=system_prompt,
            language=language,
            glossary=selected_glossary,
        )
        anchor = max(cue_sets, key=len)
        anchor_midpoints = [self._cue_midpoint(cue) for cue in anchor]
        learned_safe_chunk_size = 0

        def complete_chunk(chunk: _CorrectionChunk, label: str, chunk_index: int) -> list[AdvancedStageResult]:
            nonlocal learned_safe_chunk_size
            chunk_size = chunk.end - chunk.start
            if learned_safe_chunk_size and chunk_size > learned_safe_chunk_size:
                midpoint = chunk.start + learned_safe_chunk_size
                boundary = (anchor_midpoints[midpoint - 1] + anchor_midpoints[midpoint]) // 2
                left = _CorrectionChunk(
                    chunk.start, midpoint, chunk.start_ms, boundary, chunk.context_size
                )
                right = _CorrectionChunk(
                    midpoint, chunk.end, boundary, chunk.end_ms, chunk.context_size
                )
                return complete_chunk(left, f"{label}a", chunk_index) + complete_chunk(
                    right, f"{label}b", chunk_index
                )
            payload = self._correction_payload(
                tracks,
                cue_sets,
                chunk,
                chunk_index=chunk_index,
                chunk_count=len(chunks),
                language=language,
                glossary=selected_glossary,
            )
            prompt = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
            expected = [dict(cue) for cue in anchor[chunk.start:chunk.end]]
            try:
                result = self._complete_with_validator(
                    "correction",
                    prompt,
                    system_prompt=system_prompt,
                    language=language,
                    validator=lambda response, expected=expected: self._validate_chunk_response(
                        response, expected, language=language
                    ),
                    attempt_context=f"correction chunk {label}",
                    check_interrupt=check_interrupt,
                )
                learned_safe_chunk_size = max(learned_safe_chunk_size, chunk_size)
                return [result]
            except ProviderUnavailableError as exc:
                if not self._should_split_provider_failure(exc) or chunk_size <= 1:
                    raise
                if learned_safe_chunk_size and chunk_size <= learned_safe_chunk_size:
                    learned_safe_chunk_size = max(1, chunk_size // 2)
                midpoint = chunk.start + chunk_size // 2
                boundary = (anchor_midpoints[midpoint - 1] + anchor_midpoints[midpoint]) // 2
                left = _CorrectionChunk(
                    chunk.start, midpoint, chunk.start_ms, boundary, chunk.context_size
                )
                right = _CorrectionChunk(
                    midpoint, chunk.end, boundary, chunk.end_ms, chunk.context_size
                )
                logger.warning(
                    "correction_chunk_split_after_provider_failure label=%s cues=%s error=%s",
                    label,
                    chunk.end - chunk.start,
                    type(exc).__name__,
                )
                return complete_chunk(left, f"{label}a", chunk_index) + complete_chunk(right, f"{label}b", chunk_index)

        results: list[AdvancedStageResult] = []
        for index, chunk in enumerate(chunks, start=1):
            results.extend(complete_chunk(chunk, f"{index}/{len(chunks)}", index))
        merged_cues: list[dict[str, Any]] = []
        seen: set[tuple[int, int, str]] = set()
        for result in results:
            for cue in result.document["cues"]:
                key = (int(cue["start_ms"]), int(cue["end_ms"]), str(cue["text"]))
                if key not in seen:
                    seen.add(key)
                    merged_cues.append(dict(cue))
        merged_cues.sort(key=lambda cue: (int(cue["start_ms"]), int(cue["end_ms"]), str(cue["text"])))
        if not merged_cues:
            raise CompletionValidationError("分块校正结果为空")
        document, segments = parse_document(
            {"schema_version": self.config.schema_version, "cues": merged_cues},
            language=language,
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
        core = cues[chunk.start:chunk.end]
        context_before = cues[max(0, chunk.start - chunk.context_size):chunk.start]
        context_after = cues[chunk.end:min(len(cues), chunk.end + chunk.context_size)]
        return {
            "schema_version": INPUT_SCHEMA,
            "task": "subtitle_translation_chunk",
            "target_language": target_language,
            "source_stage": source_stage,
            "chunk": {"index": chunk_index, "count": chunk_count},
            "output_contract": {
                "schema_version": self.config.schema_version,
                "format": {"texts": ["translated text for each core cue"]},
                "rule": "Return exactly one non-empty text string per core_cues row, in the same order.",
            },
            "glossary": dict(glossary),
            "cue_columns": list(CUE_COLUMNS),
            "context_before": self._cue_rows(context_before),
            "core_cues": self._cue_rows(core),
            "context_after": self._cue_rows(context_after),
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
            core_cues = cues[chunk.start:chunk.end]
            chars_fit = self._request_chars(system_prompt, prompt) <= self.max_request_chars
            output_fit = not self.max_output_tokens or self._estimated_output_tokens(core_cues) <= self._output_token_budget()
            if chars_fit and output_fit:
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
        raw_texts = value.get("texts") if isinstance(value, dict) else value
        if isinstance(raw_texts, list) and all(isinstance(item, str) for item in raw_texts):
            if len(raw_texts) != len(expected_cues):
                raise CompletionValidationError("模型返回的 texts 数量与当前字幕块不一致")
            normalized = []
            for position, (text, expected) in enumerate(zip(raw_texts, expected_cues, strict=True), start=1):
                normalized_text = text.strip().replace("\r\n", "\n").replace("\r", "\n")
                if not normalized_text:
                    raise CompletionValidationError(f"第 {position} 条字幕的译文为空")
                normalized.append(
                    {
                        "id": expected["id"],
                        "start_ms": expected["start_ms"],
                        "end_ms": expected["end_ms"],
                        "text": normalized_text,
                    }
                )
            document = {"schema_version": self.config.schema_version, "cues": normalized}
            return parse_document(document, language=language, schema_version=self.config.schema_version)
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
        if self.max_request_chars:
            fixed = json.dumps(
                self._chunk_payload(
                    (),
                    _TranslationChunk(0, 0, 0),
                    chunk_index=1,
                    chunk_count=1,
                    glossary=selected_glossary,
                    target_language=target_language,
                    source_stage=source_stage,
                ),
                ensure_ascii=False,
                separators=(",", ":"),
            )
            if self._request_chars(system_prompt, fixed) >= self.max_request_chars:
                raise ProviderUnavailableError("翻译提示词或术语表本身超过单次请求字符上限")
        char_text_limit = (
            max(1, (self.max_request_chars - len(system_prompt) - 1_200) // 4)
            if self.max_request_chars
            else 100_000
        )
        output_text_limit = (
            max(1, self._output_token_budget() - 24)
            if self.max_output_tokens
            else 100_000
        )
        text_limit = min(char_text_limit, output_text_limit)
        source_cues = self._split_oversized_cues(source_cues, text_limit=text_limit)
        chunks = self._plan_translation_chunks(
            source_cues,
            system_prompt=system_prompt,
            glossary=selected_glossary,
            target_language=target_language,
            source_stage=source_stage,
        )
        learned_safe_chunk_size = 0

        def complete_chunk(chunk: _TranslationChunk, label: str, chunk_index: int) -> list[AdvancedStageResult]:
            nonlocal learned_safe_chunk_size
            chunk_size = chunk.end - chunk.start
            if learned_safe_chunk_size and chunk_size > learned_safe_chunk_size:
                midpoint = chunk.start + learned_safe_chunk_size
                left = _TranslationChunk(chunk.start, midpoint, min(chunk.context_size, 2))
                right = _TranslationChunk(midpoint, chunk.end, min(chunk.context_size, 2))
                return complete_chunk(left, f"{label}a", chunk_index) + complete_chunk(
                    right, f"{label}b", chunk_index
                )
            payload = self._chunk_payload(
                source_cues,
                chunk,
                chunk_index=chunk_index,
                chunk_count=len(chunks),
                glossary=selected_glossary,
                target_language=target_language,
                source_stage=source_stage,
            )
            prompt = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
            expected = [dict(cue) for cue in source_cues[chunk.start:chunk.end]]
            try:
                result = self._complete_with_validator(
                    "translation",
                    prompt,
                    system_prompt=system_prompt,
                    language=target_language,
                    validator=lambda response, expected=expected: self._validate_chunk_response(
                        response, expected, language=target_language
                    ),
                    attempt_context=f"translation chunk {label}",
                    check_interrupt=check_interrupt,
                )
                learned_safe_chunk_size = max(learned_safe_chunk_size, chunk_size)
                return [result]
            except ProviderUnavailableError as exc:
                if not self._should_split_provider_failure(exc) or chunk_size <= 1:
                    raise
                if learned_safe_chunk_size and chunk_size <= learned_safe_chunk_size:
                    learned_safe_chunk_size = max(1, chunk_size // 2)
                midpoint = chunk.start + chunk_size // 2
                left = _TranslationChunk(chunk.start, midpoint, min(chunk.context_size, 2))
                right = _TranslationChunk(midpoint, chunk.end, min(chunk.context_size, 2))
                logger.warning(
                    "translation_chunk_split_after_provider_failure label=%s cues=%s error=%s",
                    label,
                    chunk.end - chunk.start,
                    type(exc).__name__,
                )
                return complete_chunk(left, f"{label}a", chunk_index) + complete_chunk(right, f"{label}b", chunk_index)

        results: list[AdvancedStageResult] = []
        for index, chunk in enumerate(chunks, start=1):
            results.extend(complete_chunk(chunk, f"{index}/{len(chunks)}", index))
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

    def _repair_translation_residuals(
        self,
        translated: AdvancedStageResult,
        *,
        content_profile: str,
        glossary: Mapping[str, str] | None,
        target_language: str,
        check_interrupt=None,
    ) -> AdvancedStageResult:
        if not target_language.lower().startswith("zh"):
            return translated
        current = translated
        for repair_pass in range(1, 3):
            positions = [
                index
                for index, cue in enumerate(current.document["cues"])
                if _RESIDUAL_TARGET_RE.search(str(cue.get("text") or ""))
            ]
            if not positions:
                break
            repair_document = {
                "schema_version": self.config.schema_version,
                "cues": [dict(current.document["cues"][index]) for index in positions],
            }
            logger.info(
                "translation_residual_repair pass=%s cues=%s",
                repair_pass,
                len(positions),
            )
            repaired = self._translate_chunked(
                repair_document,
                content_profile=content_profile,
                glossary=glossary,
                target_language=target_language,
                source_stage="residual_repair",
                check_interrupt=check_interrupt,
            )
            merged_cues = [dict(cue) for cue in current.document["cues"]]
            for position, repaired_cue in zip(positions, repaired.document["cues"], strict=True):
                merged_cues[position]["text"] = repaired_cue["text"]
            document, segments = parse_document(
                {"schema_version": self.config.schema_version, "cues": merged_cues},
                language=target_language,
                schema_version=self.config.schema_version,
            )
            providers = list(dict.fromkeys((current.provider, repaired.provider)))
            models = list(dict.fromkeys((current.model, repaired.model)))
            reasons = list(dict.fromkeys((current.finish_reason, repaired.finish_reason)))
            current = AdvancedStageResult(
                document=document,
                segments=segments,
                json_text=document_json(document),
                provider=providers[0] if len(providers) == 1 else "mixed",
                model=models[0] if len(models) == 1 else ",".join(models),
                finish_reason=reasons[0] if len(reasons) == 1 else ",".join(reasons),
                completion_requests=current.completion_requests + repaired.completion_requests,
                provider_attempts=current.provider_attempts + repaired.provider_attempts,
                attempts=(*current.attempts, *repaired.attempts),
            )
        return current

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
