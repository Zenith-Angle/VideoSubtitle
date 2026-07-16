"""Conservative pre/post subtitle planning around a raw LLM completion client."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

from video_subtitle.domain.models import SubtitleSegment
from video_subtitle.infra.completion_clients import CompletionClient, CompletionResponse, build_completion_client
from video_subtitle.infra.errors import TranslationInterrupted
from video_subtitle.utils.file_utils import atomic_write_text


InterruptChecker = Callable[[], None]
PlanningProgress = Callable[[int, int], None]


@dataclass(frozen=True, slots=True)
class PlanningEdit:
    kind: str
    start: int
    end: int
    replacement: str
    confidence: float
    evidence_scope: str = ""
    evidence_source_ids: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class SubtitlePlan:
    source_ids: tuple[int, ...]
    layout_op: str
    original_text: str
    edits: tuple[PlanningEdit, ...] = ()
    output_parts: tuple[str, ...] = ()
    reason: str = ""
    provider: str = ""
    model: str = ""


@dataclass(frozen=True, slots=True)
class PlanningConfig:
    enabled: bool = True
    preprocess_enabled: bool = True
    postprocess_enabled: bool = True
    cache_dir: str | Path | None = None
    candidate_gap_ms: int = 50
    min_short_run: int = 3
    max_window_cues: int = 40
    merge_candidate_gap_cues: int = 6
    short_chars: int = 6
    short_duration_ms: int = 650
    suspicious_short_duration_ms: int = 3000
    max_short_duration_ms: int = 1800
    long_text_chars: int = 100
    long_occupancy_ms: int = 7000
    repair_threshold: float = 0.85
    completion_threshold: float = 0.92
    pure_prediction_threshold: float = 0.97
    predictive_completion: bool = False
    min_gap_ms: int = 1
    min_duration_ms: int = 500
    max_length_multiplier: float = 2.5
    schema_version: str = "subtitle-plan-v2"
    prompt_version: str = "subtitle-plan-prompt-v2"

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any] | None) -> "PlanningConfig":
        if not isinstance(value, Mapping):
            return cls()
        fields = {key: value[key] for key in cls.__dataclass_fields__ if key in value}
        # ConfigManager stores this block under translation.subtitle_planning;
        # retain the service spelling for direct callers as well.
        if "max_expansion_ratio" in value and "max_length_multiplier" not in fields:
            expansion = float(value["max_expansion_ratio"])
            fields["max_length_multiplier"] = 1.0 + expansion if expansion < 1.0 else expansion
        if "predictive_threshold" in value and "pure_prediction_threshold" not in fields:
            fields["pure_prediction_threshold"] = value["predictive_threshold"]
        for key in ("cache_dir",):
            if key in fields and fields[key] is not None:
                fields[key] = Path(str(fields[key]))
        for key in ("candidate_gap_ms", "min_short_run", "max_window_cues", "merge_candidate_gap_cues", "short_chars", "short_duration_ms", "suspicious_short_duration_ms", "max_short_duration_ms", "long_text_chars", "long_occupancy_ms", "min_gap_ms", "min_duration_ms"):
            if key in fields:
                fields[key] = int(fields[key])
        for key in ("repair_threshold", "completion_threshold", "pure_prediction_threshold", "max_length_multiplier"):
            if key in fields:
                fields[key] = float(fields[key])
        return cls(**fields)


@dataclass(slots=True)
class SubtitlePlanningResult:
    segments: list[SubtitleSegment]
    warnings: list[str] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)
    plans: list[SubtitlePlan] = field(default_factory=list)
    cache_key: str = ""


# Common integration names.
SubtitleEdit = PlanningEdit
PlanResult = SubtitlePlanningResult


def _time_ms(value: int | float) -> int:
    # Legacy model values are seconds (float); current model values are integer ms.
    return int(round(value * 1000)) if isinstance(value, float) else int(value)


def _source_ids(segment: Any) -> tuple[int, ...]:
    value = getattr(segment, "source_ids", None)
    if value is None:
        value = (getattr(segment, "index", 0),)
    try:
        result = tuple(int(item) for item in value)
    except (TypeError, ValueError):
        return ()
    return result


def _display_text(segment: Any, stage: str) -> str:
    if stage == "post":
        value = getattr(segment, "translation", "")
        return value if isinstance(value, str) and value else str(getattr(segment, "text", ""))
    return str(getattr(segment, "text", ""))


def _contains_hard_boundary(text: str) -> bool:
    if "\n" in text or "\r" in text:
        return True
    if any(mark in text for mark in ("♪", "♫", "♩", "♬")):
        return True
    # Speaker prefixes are not safe to merge into a single editorial span.
    return bool(re.match(r"^\s*(?:[A-Za-z][\w .-]{0,18}|[\u3400-\u9fff]{1,12})\s*[:：]\s*", text))


_PUNCTUATION = set("。！？!?.,，、；;：:…~～")
_PLANNING_SYSTEM_PROMPT = "你是字幕时间轴校对规划器。只输出 JSON。"


def _looks_truncated(text: str) -> bool:
    compact = text.strip()
    if not compact or len(compact) > 12:
        return False
    if compact[-1:] in {"，", "、", "：", ",", ":", "-", "—"}:
        return True
    if re.match(r"^(?:如果|要是|虽然|因为|但是|可是|然后|所以|只要|除非|当你|当我)", compact):
        return not re.search(r"[。！？!?…]$", compact)
    return bool(re.search(r"(?:けど|から|ので|のに|たら|なら)$", compact))


def _short_anomaly(segment: Any, config: PlanningConfig, stage: str) -> bool:
    text = _display_text(segment, stage).strip()
    duration = _time_ms(getattr(segment, "end", 0)) - _time_ms(getattr(segment, "start", 0))
    if not text or _contains_hard_boundary(text):
        return False
    if len(text) > config.short_chars:
        return False
    return duration >= config.suspicious_short_duration_ms and not any(
        char in _PUNCTUATION for char in text
    )


def _candidate_windows(segments: Sequence[Any], stage: str, config: PlanningConfig) -> list[tuple[int, int]]:
    windows: list[tuple[int, int]] = []
    n = len(segments)
    used: set[int] = set()
    i = 0
    while i < n:
        text = _display_text(segments[i], stage).strip()
        start_ms = _time_ms(getattr(segments[i], "start", 0))
        end_ms = _time_ms(getattr(segments[i], "end", 0))
        punctuation_orphan = bool(text) and len(text) <= 3 and all(char in _PUNCTUATION for char in text)
        multi_sentence = len(re.findall(r"[。！？!?]", text)) >= 2 and end_ms - start_ms >= 5000
        post_anomaly = stage == "post" and (
            len(text) > 32 or bool(re.search(r"[\u3040-\u30ff]", text))
        )
        individual = (
            len(text) >= config.long_text_chars
            or (len(text) <= config.short_chars and end_ms - start_ms >= config.suspicious_short_duration_ms)
            or punctuation_orphan
            or multi_sentence
            or post_anomaly
            or _looks_truncated(text)
        )
        if _short_anomaly(segments[i], config, stage):
            j = i
            while j + 1 < n:
                gap = _time_ms(getattr(segments[j + 1], "start", 0)) - _time_ms(getattr(segments[j], "end", 0))
                if gap < 0 or gap > config.candidate_gap_ms or not _short_anomaly(segments[j + 1], config, stage):
                    break
                j += 1
            if j - i + 1 >= config.min_short_run:
                windows.append((i, j + 1))
                used.update(range(i, j + 1))
                i = j + 1
                continue
        if individual and not _contains_hard_boundary(text):
            windows.append((i, i + 1))
            used.add(i)
            i += 1
            continue
        i += 1
    if not windows:
        return []
    max_window_cues = max(1, config.max_window_cues)
    capped: list[tuple[int, int]] = []
    for left, right in windows:
        while right - left > max_window_cues:
            capped.append((left, left + max_window_cues))
            left += max_window_cues
        capped.append((left, right))
    windows = capped
    merged = [windows[0]]
    for left, right in windows[1:]:
        current_left, current_right = merged[-1]
        gap_has_boundary = any(
            _contains_hard_boundary(_display_text(segments[index], stage))
            for index in range(current_right, left)
        )
        if (
            left == current_right
            and right - current_left <= max_window_cues
            and not gap_has_boundary
        ):
            merged[-1] = (current_left, right)
        else:
            merged.append((left, right))
    return merged


def _segment_signature(segments: Sequence[Any], stage: str) -> list[dict[str, Any]]:
    return [
        {"ids": list(_source_ids(item)), "start": _time_ms(getattr(item, "start", 0)), "end": _time_ms(getattr(item, "end", 0)), "text": _display_text(item, stage)}
        for item in segments
    ]


def _json_hash(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class SubtitlePlanningService:
    def __init__(self, completion_client: CompletionClient | None = None, config: PlanningConfig | Mapping[str, Any] | None = None, config_manager: Any | None = None) -> None:
        self.config_manager = config_manager
        if config is None and config_manager is not None:
            root = config_manager.get() if hasattr(config_manager, "get") else {}
            planning_value = root.get("subtitle_planning", {}) if isinstance(root, Mapping) else {}
            if not planning_value and isinstance(root, Mapping):
                translation = root.get("translation", {})
                if isinstance(translation, Mapping):
                    planning_value = translation.get("subtitle_planning", {})
            config = planning_value
        self.config = config if isinstance(config, PlanningConfig) else PlanningConfig.from_mapping(config)
        self.warnings: list[str] = []
        if completion_client is None and config_manager is not None:
            self.completion_client = build_completion_client(config_manager, self.warnings)
        else:
            self.completion_client = completion_client

    def cache_identity(self, stage: str, segments: Sequence[Any], *, translation_signature: str = "") -> dict[str, Any]:
        provider, model, endpoint = self._provider_summary()
        return {
            "stage": stage,
            "source_language": str(getattr(segments[0], "language", "auto")) if segments else "auto",
            "input": _segment_signature(segments, stage="pre"),
            "translation": translation_signature or _json_hash(_segment_signature(segments, stage="post")),
            "schema": self.config.schema_version,
            "prompt": self.config.prompt_version,
            "planning_config": {
                "repair": self.config.repair_threshold,
                "completion": self.config.completion_threshold,
                "pure": self.config.pure_prediction_threshold,
                "predictive_completion": self.config.predictive_completion,
                "max_length_multiplier": self.config.max_length_multiplier,
                "min_gap_ms": self.config.min_gap_ms,
                "min_duration_ms": self.config.min_duration_ms,
                "max_short_duration_ms": self.config.max_short_duration_ms,
                "candidate_gap_ms": self.config.candidate_gap_ms,
                "min_short_run": self.config.min_short_run,
                "short_chars": self.config.short_chars,
                "short_duration_ms": self.config.short_duration_ms,
                "suspicious_short_duration_ms": self.config.suspicious_short_duration_ms,
                "long_text_chars": self.config.long_text_chars,
                "long_occupancy_ms": self.config.long_occupancy_ms,
                "max_window_cues": self.config.max_window_cues,
                "merge_candidate_gap_cues": self.config.merge_candidate_gap_cues,
            },
            "provider": provider,
            "model": model,
            "endpoint": endpoint,
            "provider_options": self._provider_options_summary(),
            "system_prompt_hash": _json_hash(_PLANNING_SYSTEM_PROMPT),
        }

    def _provider_summary(self) -> tuple[str, str, str]:
        client = self.completion_client
        if client is None:
            return "", "", ""
        clients = getattr(client, "clients", [client])
        providers = [str(getattr(item, "name", "")) for item in clients]
        models = [str(getattr(getattr(item, "config", None), "model", "")) for item in clients]
        endpoints = [_redact_endpoint(str(getattr(getattr(item, "config", None), "base_url", ""))) for item in clients]
        return ",".join(providers), ",".join(models), ",".join(endpoints)

    def _provider_options_summary(self) -> list[dict[str, str]]:
        client = self.completion_client
        if client is None:
            return []
        clients = getattr(client, "clients", [client])
        return [
            {
                "thinking": str(getattr(getattr(item, "config", None), "thinking", "")),
                "reasoning_effort": str(getattr(getattr(item, "config", None), "reasoning_effort", "")),
            }
            for item in clients
        ]

    def _cache_path(self, key: str) -> Path | None:
        if self.config.cache_dir is None:
            return None
        path = Path(self.config.cache_dir) / "planning"
        path.mkdir(parents=True, exist_ok=True)
        return path / f"{key}.json"

    def _provider_plan(self, prompt: str, check_interrupt: InterruptChecker | None) -> tuple[str, str, str, str]:
        if self.completion_client is None:
            raise RuntimeError("completion client unavailable")
        try:
            response = self.completion_client.complete(prompt, system_prompt=_PLANNING_SYSTEM_PROMPT, check_interrupt=check_interrupt)
        except TypeError as exc:
            if "unexpected keyword" not in str(exc) and "positional argument" not in str(exc):
                raise
            response = self.completion_client.complete(prompt, check_interrupt=check_interrupt)
        if isinstance(response, str):
            return response, getattr(self.completion_client, "name", ""), "", ""
        return response.text, response.provider, response.model, ""

    def plan(
        self,
        stage: str,
        segments: Sequence[SubtitleSegment],
        callbacks: Any | None = None,
        check_interrupt: InterruptChecker | None = None,
        progress_callback: PlanningProgress | None = None,
    ) -> SubtitlePlanningResult:
        if stage not in {"pre", "post"}:
            raise ValueError("stage must be 'pre' or 'post'")
        checker = check_interrupt
        if checker is None and callable(callbacks):
            checker = callbacks
        if checker is None and callbacks is not None and callable(getattr(callbacks, "check_interrupt", None)):
            checker = callbacks.check_interrupt
        source = list(segments)
        warnings = list(self.warnings)
        if not self.config.enabled or (stage == "pre" and not self.config.preprocess_enabled) or (stage == "post" and not self.config.postprocess_enabled):
            return SubtitlePlanningResult(source.copy(), warnings, {"provider": "", "accepted": 0, "skipped": 0, "fallback_windows": 0, "candidate_windows": 0})
        key = _json_hash(self.cache_identity(stage, source))
        windows = _candidate_windows(source, stage, self.config)
        output = source.copy()
        plans: list[SubtitlePlan] = []
        accepted = skipped = fallback = 0
        provider = model = ""
        # Apply from the end so a merge/split cannot invalidate later source indexes.
        total_windows = len(windows)
        for position, (left, right) in enumerate(reversed(windows), start=1):
            if progress_callback:
                progress_callback(position - 1, total_windows)
            if checker:
                checker()
            window = source[left:right]
            expected = tuple(dict.fromkeys(item for segment in window for item in _source_ids(segment)))
            if not expected:
                warnings.append(f"窗口 {left}:{right} source_ids 非法，已回退")
                skipped += 1
                fallback += 1
                continue
            adjacent = self._adjacent_context(source, left, right, stage)
            prompt = self._prompt(stage, window, adjacent, expected)
            adjacent_ids = {
                int(source_id)
                for item in adjacent
                for source_id in item.get("source_ids", [])
            }
            raw_plan: dict[str, Any] | None = None
            parsed: SubtitlePlan | None = None
            cache = self._cache_path(key + "-" + _json_hash({"ids": expected, "stage": stage}))
            cache_loaded = False
            for attempt in range(2):
                try:
                    if attempt == 0 and cache and cache.exists():
                        cache_loaded = True
                        raw_plan = json.loads(cache.read_text(encoding="utf-8"))
                    else:
                        cache_loaded = False
                        text, provider, model, _ = self._provider_plan(prompt, checker)
                        raw_plan = self._parse_json(text)
                except TranslationInterrupted:
                    raise
                except Exception as exc:
                    if cache_loaded and cache:
                        cache.unlink(missing_ok=True)
                        warnings.append(f"窗口 {left}:{right} 规划缓存损坏，已重新请求模型")
                        continue
                    warnings.append(f"窗口 {left}:{right} completion 不可用，保留原文：{_short_message(exc)}")
                    break
                parsed, parse_warnings = self._validate_plan(raw_plan, expected, window, stage, adjacent_ids)
                warnings.extend(parse_warnings)
                if parsed is not None:
                    break
                if cache_loaded and cache:
                    cache.unlink(missing_ok=True)
                    warnings.append(f"窗口 {left}:{right} 规划缓存未通过校验，已重新请求模型")
                    continue
                break
            if parsed is None:
                skipped += 1
                fallback += 1
                continue
            replacement = self._apply_plan(output, left, right, parsed, stage, source)
            if replacement:
                plans.append(parsed)
                accepted += 1
                output[left:right] = replacement
                if cache and not cache_loaded and raw_plan is not None:
                    try:
                        atomic_write_text(cache, json.dumps(raw_plan, ensure_ascii=False, sort_keys=True))
                    except OSError as exc:
                        warnings.append(f"窗口 {left}:{right} 规划缓存写入失败：{_short_message(exc)}")
            else:
                if cache_loaded and cache:
                    cache.unlink(missing_ok=True)
                warnings.append(f"窗口 {left}:{right} 时间/parts 无法安全应用，已回退")
                skipped += 1
                fallback += 1
        if progress_callback:
            progress_callback(total_windows, total_windows)
        summary = {"provider": provider, "model": model, "accepted": accepted, "skipped": skipped, "fallback_windows": fallback, "candidate_windows": len(windows)}
        plans.reverse()
        output = [replace(segment, index=index) for index, segment in enumerate(output, start=1)]
        if not self._timeline_valid(output):
            warnings.append("规划后时间轴未通过全局校验，已回退全部规划窗口")
            return SubtitlePlanningResult(
                source.copy(),
                warnings,
                {**summary, "accepted": 0, "fallback_windows": len(windows)},
                [],
                key,
            )
        return SubtitlePlanningResult(output, warnings, summary, plans, key)

    @staticmethod
    def _timeline_valid(segments: Sequence[Any]) -> bool:
        previous_end: int | None = None
        for segment in segments:
            start = _time_ms(getattr(segment, "start", 0))
            end = _time_ms(getattr(segment, "end", 0))
            if end <= start or (previous_end is not None and start < previous_end):
                return False
            previous_end = end
        return True

    @staticmethod
    def _parse_json(text: str) -> dict[str, Any]:
        content = text.strip()
        if content.startswith("```"):
            content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.IGNORECASE | re.DOTALL).strip()
        data = json.loads(content)
        if not isinstance(data, dict):
            raise ValueError("规划响应必须是 JSON object")
        return data

    def _adjacent_context(self, source: Sequence[Any], left: int, right: int, stage: str) -> list[dict[str, Any]]:
        context: list[dict[str, Any]] = []
        for index in (left - 1, right):
            if 0 <= index < len(source):
                item = source[index]
                context.append({"source_ids": list(_source_ids(item)), "start_ms": _time_ms(getattr(item, "start", 0)), "end_ms": _time_ms(getattr(item, "end", 0)), "source_text": str(getattr(item, "text", "")), "text": _display_text(item, stage), "readonly": True})
        return context

    def _prompt(self, stage: str, window: Sequence[Any], adjacent: Sequence[Mapping[str, Any]], expected: tuple[int, ...]) -> str:
        canonical_original = "\n".join(_display_text(item, stage) for item in window)
        rows = [{"source_ids": list(_source_ids(item)), "start_ms": _time_ms(getattr(item, "start", 0)), "end_ms": _time_ms(getattr(item, "end", 0)), "source_text": str(getattr(item, "text", "")), "text": _display_text(item, stage)} for item in window]
        return json.dumps(
            {
                "stage": stage,
                "source_ids": list(expected),
                "window": rows,
                "adjacent_readonly": list(adjacent),
                "canonical_original_text": canonical_original,
                "schema": self.config.schema_version,
                "instructions": (
                    "你正在整理影片字幕。合并被错误切碎的词句，按自然对白拆分长句，并可对明显残缺的句子做谨慎补全。"
                    "pre 阶段处理原语字幕，post 阶段处理中文字幕；不得修改只读邻接字幕。"
                    "返回单个 JSON object，字段必须为 source_ids、layout_op(keep|merge|split)、original_text、edits、output_parts、reason。"
                    "所有 edit 的 codepoint start/end 必须以 canonical_original_text 为基准。repair 必须替换非空区间；"
                    "completion 必须在 start=end 的位置插入补全文本；edit 必须给 replacement、confidence、"
                    "evidence_scope(adjacent 或 predictive) 和 evidence_source_ids。adjacent 只能引用 adjacent_readonly 中的 ID。"
                    "output_parts 必须是纯字符串数组，例如 [\"第一句\",\"第二句\"]，不要包成对象。"
                    "只覆盖窗口 source_ids，禁止输出时间轴、Markdown 或解释。"
                ),
            },
            ensure_ascii=False,
        )

    def _validate_plan(self, data: Mapping[str, Any], expected: tuple[int, ...], window: Sequence[Any], stage: str, adjacent_source_ids: set[int] | None = None) -> tuple[SubtitlePlan | None, list[str]]:
        warnings: list[str] = []
        ids = data.get("source_ids")
        try:
            actual = tuple(int(item) for item in ids)
        except (TypeError, ValueError):
            return None, ["规划 source_ids 非法，已回退"]
        if actual != expected:
            return None, [f"规划 source_ids 不连续或缺失（期望 {expected}，实际 {actual}），已回退"]
        layout = str(data.get("layout_op") or "keep")
        if layout not in {"keep", "merge", "split"}:
            return None, [f"规划 layout_op={layout!r} 非法，已回退"]
        original = data.get("original_text")
        source_text = "\n".join(_display_text(item, stage) for item in window)
        if not isinstance(original, str) or original != source_text:
            original = source_text
            warnings.append("规划 original_text 与输入不一致，按输入修正")
        raw_edits = data.get("edits", [])
        if not isinstance(raw_edits, list):
            return None, ["规划 edits 不是数组，已回退"]
        edits: list[PlanningEdit] = []
        for item in raw_edits:
            if not isinstance(item, Mapping):
                warnings.append("忽略非法 edit")
                continue
            try:
                evidence_ids = tuple(dict.fromkeys(int(value) for value in item.get("evidence_source_ids", [])))
                edit = PlanningEdit(str(item.get("kind", "")), int(item.get("start")), int(item.get("end")), str(item.get("replacement", "")), float(item.get("confidence")), str(item.get("evidence_scope", "")), evidence_ids)
            except (TypeError, ValueError):
                warnings.append("忽略字段非法的 edit")
                continue
            threshold = self.config.repair_threshold
            if edit.kind == "completion":
                if edit.start != edit.end or not edit.replacement:
                    warnings.append("completion edit 必须是非空插入，已跳过")
                    continue
                evidence = edit.evidence_scope.lower()
                claims_adjacent = evidence in {"neighbor", "adjacent", "context", "邻接", "相邻"}
                adjacent_evidence_valid = (
                    claims_adjacent
                    and bool(edit.evidence_source_ids)
                    and set(edit.evidence_source_ids) <= (adjacent_source_ids or set())
                )
                if claims_adjacent and not adjacent_evidence_valid:
                    warnings.append("completion 的邻接证据 ID 无效，按 pure predictive 校验")
                threshold = self.config.completion_threshold if adjacent_evidence_valid else self.config.pure_prediction_threshold
                if not adjacent_evidence_valid and not self.config.predictive_completion:
                    warnings.append("pure predictive completion 未启用，已跳过")
                    continue
            elif edit.kind != "repair":
                warnings.append(f"忽略未知 edit kind={edit.kind!r}")
                continue
            elif edit.start == edit.end:
                warnings.append("repair edit 不得用于插入内容，已跳过")
                continue
            if not math.isfinite(edit.confidence) or not 0 <= edit.confidence <= 1:
                warnings.append("edit confidence 必须是 0 到 1 的有限数值，已跳过")
                continue
            if edit.confidence < threshold:
                warnings.append(f"低置信 {edit.kind} edit 已跳过（{edit.confidence:.2f} < {threshold:.2f}）")
                continue
            if edit.start < 0 or edit.end < edit.start or edit.end > len(original):
                warnings.append("edit 区间越界，已跳过")
                continue
            if any(ord(char) < 32 and char not in "\n\r\t" for char in edit.replacement) or "-->" in edit.replacement:
                warnings.append("edit replacement 含控制字符/SRT 箭头，已跳过")
                continue
            edits.append(edit)
        edits.sort(key=lambda item: (item.start, item.end))
        valid_edits: list[PlanningEdit] = []
        cursor = 0
        for edit in edits:
            if edit.start < cursor:
                warnings.append("edit 重叠，后续 edit 已跳过")
                continue
            valid_edits.append(edit)
            cursor = edit.end
        edits = valid_edits
        edited = original
        for edit in reversed(edits):
            edited = edited[:edit.start] + edit.replacement + edited[edit.end:]
        if len(original) and len(edited) > max(len(original) * self.config.max_length_multiplier, len(original) + 8):
            return None, warnings + ["规划文本长度膨胀过大，已回退"]
        raw_parts = data.get("output_parts")
        if raw_parts is None:
            parts = tuple(edited.split("\n"))
        elif isinstance(raw_parts, list) and all(isinstance(item, str) for item in raw_parts):
            parts = tuple(raw_parts)
            if "".join(parts) != edited.replace("\n", "") and "\n".join(parts) != edited:
                return None, warnings + ["output_parts 无法由 edits 重放得到，已回退"]
        elif isinstance(raw_parts, list) and all(isinstance(item, Mapping) and isinstance(item.get("text"), str) for item in raw_parts):
            part_ids_valid = True
            for item in raw_parts:
                try:
                    part_ids = tuple(dict.fromkeys(int(value) for value in item.get("source_ids", [])))
                except (TypeError, ValueError):
                    part_ids_valid = False
                    break
                if not part_ids or not set(part_ids) <= set(expected):
                    part_ids_valid = False
                    break
            if not part_ids_valid:
                return None, warnings + ["output_parts 对象引用了窗口外 source_ids，已回退"]
            parts = tuple(str(item["text"]) for item in raw_parts)
            warnings.append("已兼容模型返回的 output_parts 对象格式")
            if "".join(parts) != edited.replace("\n", "") and "\n".join(parts) != edited:
                return None, warnings + ["output_parts 无法由 edits 重放得到，已回退"]
        else:
            return None, warnings + ["规划 output_parts 非法，已回退"]
        if not parts or any(not item.strip() for item in parts):
            return None, warnings + ["output_parts 含空字幕，已回退"]
        if not edits and "".join(parts) != "".join(original.split("\n")) and "\n".join(parts) != original:
            return None, warnings + ["无 edit 时字符不保真，已回退"]
        return SubtitlePlan(actual, layout, original, tuple(edits), parts, str(data.get("reason") or "")), warnings

    def _apply_plan(self, output: list[Any], left: int, right: int, plan: SubtitlePlan, stage: str, source: Sequence[Any]) -> list[Any]:
        window = source[left:right]
        parts = list(plan.output_parts)
        if not parts:
            return []
        span_start = _time_ms(getattr(window[0], "start", 0))
        next_start = _time_ms(getattr(source[right], "start", 0)) if right < len(source) else _time_ms(getattr(window[-1], "end", 0))
        span_end = min(_time_ms(getattr(window[-1], "end", 0)), next_start - self.config.min_gap_ms)
        if span_end <= span_start:
            return []
        if len(parts) > 1:
            intervals = self._allocate_intervals(parts, span_start, span_end)
            combined = tuple(item for group in (_source_ids(item) for item in window) for item in group)
            if len(parts) == len(window):
                ids = [_source_ids(item) for item in window]
            else:
                ids = [combined for _ in parts]
        else:
            if span_end - span_start < self.config.min_duration_ms:
                return []
            intervals = [(span_start, span_end)]
            ids = [tuple(item for group in (_source_ids(item) for item in window) for item in group)]
        if not intervals or len(intervals) != len(parts):
            return []
        result: list[Any] = []
        for index, (part, (start_ms, end_ms), source_ids) in enumerate(zip(parts, intervals, ids)):
            original_segment = window[min(index, len(window) - 1)]
            if len(part.strip()) <= self.config.short_chars:
                end_ms = min(end_ms, start_ms + self.config.max_short_duration_ms)
            if end_ms <= start_ms:
                return []
            result.append(self._clone_segment(original_segment, part, start_ms, end_ms, stage, source_ids))
        return result

    def _allocate_intervals(self, parts: Sequence[str], span_start: int, span_end: int) -> list[tuple[int, int]]:
        # Allocate the hard source span by reading load; unused time after short parts stays blank.
        weights = [max(1, sum(2 if char in _PUNCTUATION else 1 for char in part.strip())) for part in parts]
        total = sum(weights)
        available = span_end - span_start - self.config.min_gap_ms * (len(parts) - 1)
        minimum_total = self.config.min_duration_ms * len(parts)
        if available < minimum_total:
            return []
        distributable = available - minimum_total
        result = []
        cursor = span_start
        for index, weight in enumerate(weights):
            consumed = sum(end - start for start, end in result)
            duration = (
                available - consumed
                if index == len(weights) - 1
                else self.config.min_duration_ms + distributable * weight // total
            )
            if len(parts[index].strip()) <= self.config.short_chars:
                duration = min(duration, self.config.max_short_duration_ms)
            end = cursor + duration
            result.append((cursor, end))
            cursor = end + self.config.min_gap_ms
        if result and result[-1][1] > span_end:
            return []
        return result

    @staticmethod
    def _clone_segment(segment: Any, text: str, start_ms: int, end_ms: int, stage: str, source_ids: tuple[int, ...]) -> Any:
        start_value: Any = start_ms / 1000 if isinstance(getattr(segment, "start", 0), float) else start_ms
        end_value: Any = end_ms / 1000 if isinstance(getattr(segment, "end", 0), float) else end_ms
        values: dict[str, Any] = {"start": start_value, "end": end_value}
        if stage == "post":
            values["translation"] = text
        else:
            values["text"] = text
        try:
            cloned = replace(segment, **values)
        except TypeError:
            cloned = replace(segment, **{key: value for key, value in values.items() if key in {"start", "end", "text", "translation"}})
        # Root integration adds this field; retain compatibility with the pre-field model in this checkout.
        try:
            setattr(cloned, "source_ids", source_ids)
        except (AttributeError, TypeError):
            pass
        return cloned


def _short_message(exc: BaseException) -> str:
    message = str(exc).replace("\n", " ")
    return message[:180] + ("..." if len(message) > 180 else "")


def _redact_endpoint(endpoint: str) -> str:
    # Cache identity must never contain a query-string credential.
    return re.sub(r"([?&](?:key|api[_-]?key|token|secret)=)[^&]+", r"\1<redacted>", endpoint)


# Constructor spelling used by a few integrations.
SubtitlePlanner = SubtitlePlanningService
