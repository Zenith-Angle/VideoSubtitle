"""DeepSeek 字幕翻译 prompt A/B 测试脚本。

读取 release/config.json 中的 deepseek_flash 配置，对整份 SRT 进行多方案
批量翻译，并输出每个方案的译文 SRT 与聚合质量统计。默认仅生成 dry-run
计划；只有显式传入 --execute 才会发起网络请求。脚本不打印 API Key 或字幕内容。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx


ROOT = Path(__file__).resolve().parents[1]
RELEASE_CONFIG = ROOT / "release" / "config.json"

SRT_BLOCK_RE = re.compile(
    r"(?P<index>\d+)\s*\n"
    r"(?P<start>\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*"
    r"(?P<end>\d{2}:\d{2}:\d{2},\d{3})\s*\n"
    r"(?P<text>.*?)(?=\n\s*\n|\Z)",
    re.S,
)


@dataclass(slots=True)
class SrtBlock:
    index: int
    start: str
    end: str
    text: str


@dataclass(slots=True)
class Candidate:
    key: str
    name: str
    system_prompt: str
    user_instructions: list[str]
    use_context: bool = False
    # Kept for fixture/backward compatibility; run-level CLI temperature wins.
    temperature: float = 0.2


class ResponseIntegrityError(ValueError):
    """The provider returned a response that cannot be trusted."""


class BudgetExceeded(RuntimeError):
    """A configured request or token budget would be exceeded."""


DEFAULT_TEMPERATURE = 0.2
DEFAULT_MAX_TOKENS = 12_000
DEFAULT_MAX_RETRY_WAIT = 30.0
DEFAULT_MAX_ATTEMPTS = 3
MAX_ALLOWED_ATTEMPTS = 5


SUBTITLE_SYSTEM_PROMPT = (
    "你是一名专业的日译中字幕翻译员。只根据当前输入条目翻译，保持事实、否定、"
    "语气、人物关系和指代，不增删信息，不美化，不审查，不猜测破碎的 ASR/OCR 文本。"
    "始终遵守用户给出的输出格式。"
)

BASE_TRANSLATION_INSTRUCTIONS = [
    "将待翻译条目中的日语逐条准确翻译为简体中文。",
    "保留原文的否定、语气、人物关系和指代；不要增删信息、改写事实、美化或审查内容。",
    "遇到破碎、疑似 ASR/OCR 错误的原文，只按可见文字翻译，不要凭空猜测或补写。",
    "每个输入条目必须对应一条输出，不合并、不拆分、不跳过。",
    "只输出连续的“序号. 译文”列表，每行一条，不输出解释、原文、上下文、JSON 或 Markdown。",
]

STYLE_INSTRUCTIONS = [
    "在不改变原意的前提下，使用自然、简洁、口语化的中文字幕表达。",
]

FAITHFUL_NATURAL_INSTRUCTIONS = [
    "先忠实判断每条可确定的含义，再用自然简体中文语序和口语表达；不要保留生硬的日语语序。",
    "只可在含义明确时调整语序、功能词和中文中可自然省略的成分，不得新增角色、说话人、动作、对象、因果、时间、人物关系或称谓。",
    "原文破碎或疑似识别错误时，只翻译可确定部分并保留不确定性，不要把猜测写成完整事实。",
    "表达尽量简洁，但不得删掉否定、程度、对象、数量、先后关系、语气或关键重复。",
]

RAW_DIRECT_INSTRUCTIONS = list(BASE_TRANSLATION_INSTRUCTIONS)
SUBTITLE_STYLE_INSTRUCTIONS = list(BASE_TRANSLATION_INSTRUCTIONS) + list(STYLE_INSTRUCTIONS)
FAITHFUL_NATURAL_DIRECT_INSTRUCTIONS = list(BASE_TRANSLATION_INSTRUCTIONS) + list(
    FAITHFUL_NATURAL_INSTRUCTIONS
)

CANDIDATES = [
    Candidate(
        key="raw",
        name="raw direct",
        system_prompt=SUBTITLE_SYSTEM_PROMPT,
        user_instructions=RAW_DIRECT_INSTRUCTIONS,
        use_context=False,
    ),
    Candidate(
        key="subtitle",
        name="subtitle style",
        system_prompt=SUBTITLE_SYSTEM_PROMPT,
        user_instructions=SUBTITLE_STYLE_INSTRUCTIONS,
        use_context=False,
    ),
    Candidate(
        key="context",
        name="scene context",
        system_prompt=SUBTITLE_SYSTEM_PROMPT,
        user_instructions=SUBTITLE_STYLE_INSTRUCTIONS,
        use_context=True,
    ),
    Candidate(
        key="faithful-natural",
        name="faithful natural direct",
        system_prompt=SUBTITLE_SYSTEM_PROMPT,
        user_instructions=FAITHFUL_NATURAL_DIRECT_INSTRUCTIONS,
        use_context=False,
    ),
]


TIMESTAMP_RE = re.compile(
    r"^(?P<start>\d{2}:\d{2}:\d{2},\d{3})\s+-->\s+"
    r"(?P<end>\d{2}:\d{2}:\d{2},\d{3})$"
)


def _timestamp_ms(value: str) -> int:
    hours, minutes, rest = value.split(":")
    seconds, millis = rest.split(",")
    if int(minutes) >= 60 or int(seconds) >= 60:
        raise ValueError("时间轴字段越界")
    return ((int(hours) * 60 + int(minutes)) * 60 + int(seconds)) * 1000 + int(millis)


def parse_srt(path: Path) -> list[SrtBlock]:
    """Parse an SRT and reject any malformed or silently skipped content."""
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as exc:
        raise ValueError("SRT 读取失败") from exc
    stripped = text.strip()
    if not stripped:
        raise ValueError("SRT 解析失败")

    # SRT blocks are separated by a blank line. A strict block parser makes
    # malformed text observable instead of silently skipping it with finditer.
    chunks = re.split(r"\r?\n[ \t]*\r?\n", stripped)
    blocks: list[SrtBlock] = []
    for chunk in chunks:
        lines = chunk.splitlines()
        if len(lines) < 3 or not re.fullmatch(r"\d+", lines[0].strip()):
            raise ValueError("SRT 解析失败")
        timestamp = TIMESTAMP_RE.fullmatch(lines[1].strip())
        if not timestamp:
            raise ValueError("SRT 时间轴格式错误")
        start = timestamp.group("start")
        end = timestamp.group("end")
        try:
            if _timestamp_ms(end) <= _timestamp_ms(start):
                raise ValueError("时间轴必须为正时长")
        except ValueError as exc:
            raise ValueError("SRT 时间轴顺序错误") from exc
        subtitle = "\n".join(lines[2:]).strip()
        if not subtitle:
            raise ValueError("SRT 字幕文本为空")
        # A missing blank separator would otherwise be absorbed as subtitle text.
        for pos, line in enumerate(lines[2:-1], start=2):
            if re.fullmatch(r"\d+", line.strip()) and TIMESTAMP_RE.fullmatch(lines[pos + 1].strip()):
                raise ValueError("SRT 缺少区块分隔")
        blocks.append(
            SrtBlock(
                index=int(lines[0].strip()),
                start=start,
                end=end,
                text=re.sub(r"\s+", " ", subtitle),
            )
        )

    for expected, block in enumerate(blocks, start=1):
        if block.index != expected:
            raise ValueError("SRT 序号必须从 1 连续递增")
    return blocks


def load_deepseek_profile() -> dict[str, str]:
    try:
        cfg = json.loads(RELEASE_CONFIG.read_text(encoding="utf-8-sig"))
        profile = cfg["llm"]["profiles"]["deepseek_flash"]
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise RuntimeError("DeepSeek 配置不可用") from exc
    if not profile.get("api_key"):
        raise RuntimeError("DeepSeek API key 未配置")
    return {
        "api_key": profile["api_key"],
        "base_url": profile["base_url"].rstrip("/"),
        "model": profile["model_id"],
    }


def build_user_prompt(
    batch: list[SrtBlock],
    candidate: Candidate,
    before_context: list[SrtBlock],
    after_context: list[SrtBlock],
) -> str:
    parts = list(candidate.user_instructions)
    if candidate.use_context and (before_context or after_context):
        parts.append("\n上下文参考：")
        for item in before_context:
            parts.append(f"  前文 {item.index}. {item.text}")
        for item in after_context:
            parts.append(f"  后文 {item.index}. {item.text}")
    parts.append("\n待翻译条目：")
    for i, item in enumerate(batch, start=1):
        parts.append(f"  {i}. {item.text}")
    parts.append("\n请输出译文：")
    return "\n".join(parts)


def parse_numbered(content: str, expected: int) -> list[str]:
    if expected <= 0:
        raise ValueError("期望条数必须为正数")
    lines = content.splitlines()
    if len(lines) != expected or any(not line.strip() for line in lines):
        raise ValueError("返回条数或空行异常")
    translations: list[str] = []
    seen: set[int] = set()
    for line in lines:
        match = re.fullmatch(r"\s*(\d+)\.\s+(.+?)\s*", line)
        if not match:
            raise ValueError("返回格式必须为连续的‘序号. 译文’")
        number = int(match.group(1))
        translation = match.group(2).strip()
        if number != len(translations) + 1:
            raise ValueError("返回序号不连续")
        if number < 1 or number > expected or number in seen or not translation:
            raise ValueError("返回序号重复、越界或译文为空")
        seen.add(number)
        translations.append(translation)
    if seen != set(range(1, expected + 1)):
        raise ValueError("返回序号不连续")
    return translations


def split_scenes(blocks: list[SrtBlock], gap_seconds: float = 30.0) -> list[list[SrtBlock]]:
    if gap_seconds < 0:
        raise ValueError("场景间隔不能为负数")
    if not blocks:
        return []
    scenes: list[list[SrtBlock]] = [[blocks[0]]]
    threshold = gap_seconds * 1000
    for previous, current in zip(blocks, blocks[1:]):
        if _timestamp_ms(current.start) - _timestamp_ms(previous.end) >= threshold:
            scenes.append([])
        scenes[-1].append(current)
    return scenes


def iter_batches(
    blocks: list[SrtBlock],
    batch_size: int,
    context_before: int,
    context_after: int,
    scene_gap_seconds: float = 30.0,
) -> list[tuple[list[SrtBlock], list[SrtBlock], list[SrtBlock]]]:
    if context_before < 0 or context_after < 0:
        raise ValueError("上下文条数不能为负数")
    result: list[tuple[list[SrtBlock], list[SrtBlock], list[SrtBlock]]] = []
    for scene in split_scenes(blocks, scene_gap_seconds):
        size = len(scene) if batch_size <= 0 else batch_size
        for start in range(0, len(scene), size):
            batch = scene[start : start + size]
            before = scene[max(0, start - context_before) : start]
            after = scene[start + len(batch) : start + len(batch) + context_after]
            result.append((batch, before, after))
    return result


def quality_stats(blocks: list[SrtBlock], translations: list[str]) -> dict[str, Any]:
    empty = sum(1 for item in translations if not item.strip())
    numbered_leak = sum(1 for item in translations if re.search(r"(?m)^\s*\d+\.\s+", item))
    timeline_leak = sum(1 for item in translations if "-->" in item)
    japanese_left = sum(1 for item in translations if re.search(r"[\u3040-\u30ff]", item))
    too_long = sum(1 for item in translations if len(item.strip()) > 32)
    avg_len = round(sum(len(item.strip()) for item in translations) / max(1, len(translations)), 2)
    return {
        "items": len(blocks),
        "empty": empty,
        "numbered_leak": numbered_leak,
        "timeline_leak": timeline_leak,
        "japanese_left": japanese_left,
        "too_long_over_32": too_long,
        "avg_len": avg_len,
    }


def max_tokens_for_batch(expected: int, limit: int = DEFAULT_MAX_TOKENS) -> int:
    if expected <= 0 or limit <= 0:
        raise ValueError("条数和 max token 限制必须为正数")
    return min(limit, max(512, expected * 96 + 300))


def build_payload(
    profile: dict[str, str],
    candidate: Candidate,
    prompt: str,
    expected: int,
    *,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens_limit: int = DEFAULT_MAX_TOKENS,
) -> dict[str, Any]:
    return {
        "model": profile["model"],
        "messages": [
            {"role": "system", "content": candidate.system_prompt},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens_for_batch(expected, max_tokens_limit),
        "thinking": {"type": "disabled"},
        "stream": False,
    }


def estimate_input_tokens(payload: dict[str, Any]) -> int:
    """Return a deterministic conservative upper bound for input tokens.

    DeepSeek's tokenizer is not bundled with this utility. Counting UTF-8 bytes
    plus small per-message/JSON framing overhead is intentionally conservative
    and is used only for budget reservation, never billed-token accounting.
    """
    messages = payload.get("messages")
    if not isinstance(messages, list):
        raise ValueError("payload messages 异常")
    total_bytes = 0
    for message in messages:
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise ValueError("payload message content 异常")
        total_bytes += len(message["content"].encode("utf-8"))
        total_bytes += len(str(message.get("role", "")).encode("utf-8")) + 8
    return total_bytes + 32


def payload_hash(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _atomic_json_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def _atomic_text_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


@dataclass(slots=True)
class RequestBudget:
    max_requests: int | None = None
    max_total_tokens: int | None = None
    requests_made: int = 0
    reserved_input_tokens: int = 0
    reserved_output_tokens: int = 0
    reserved_tokens: int = 0

    def reserve(self, input_tokens: int, max_output_tokens: int | None = None) -> None:
        if max_output_tokens is None:
            # Backward-compatible shorthand for callers that only reserve output.
            max_output_tokens = input_tokens
            input_tokens = 0
        if input_tokens < 0 or max_output_tokens < 0:
            raise ValueError("token reservation cannot be negative")
        request_tokens = input_tokens + max_output_tokens
        if self.max_requests is not None and self.requests_made >= self.max_requests:
            raise BudgetExceeded("max-requests budget exceeded")
        if self.max_total_tokens is not None and self.reserved_tokens + request_tokens > self.max_total_tokens:
            raise BudgetExceeded("max-total-tokens budget exceeded")
        self.requests_made += 1
        self.reserved_input_tokens += input_tokens
        self.reserved_output_tokens += max_output_tokens
        self.reserved_tokens += request_tokens


def _retry_delay(response: httpx.Response, attempt: int, max_retry_wait: float) -> float:
    raw = response.headers.get("Retry-After")
    try:
        delay = float(raw) if raw is not None else float(2 ** (attempt - 1))
        if not math.isfinite(delay):
            raise ValueError
    except (TypeError, ValueError):
        delay = float(2 ** (attempt - 1))
    return min(max_retry_wait, max(0.0, delay))


def _read_cached_response(cache_file: Path, payload: dict[str, Any]) -> dict[str, Any] | None:
    if not cache_file.exists():
        return None
    try:
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        if cached.get("payload_sha256") != payload_hash(payload):
            return None
        response = cached.get("response")
        if not isinstance(response, dict):
            return None
        return response
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None


def _validate_response(data: Any, expected: int) -> tuple[list[str], dict[str, Any]]:
    if not isinstance(data, dict):
        raise ResponseIntegrityError("响应结构异常")
    choices = data.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise ResponseIntegrityError("响应 choices 异常")
    choice = choices[0]
    if choice.get("finish_reason") != "stop":
        raise ResponseIntegrityError("响应 finish_reason 非 stop")
    message = choice.get("message")
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        raise ResponseIntegrityError("响应内容异常")
    try:
        translations = parse_numbered(message["content"], expected)
    except ValueError as exc:
        raise ResponseIntegrityError("响应编号或译文异常") from exc
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    return translations, {"usage": usage, "finish_reason": "stop"}


def call_deepseek(
    client: httpx.Client,
    profile: dict[str, str],
    candidate: Candidate,
    prompt: str,
    batch_no: int,
    total_batches: int,
    expected: int,
    *,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens_limit: int = DEFAULT_MAX_TOKENS,
    cache_dir: Path | None = None,
    budget: RequestBudget | None = None,
    max_retry_wait: float = DEFAULT_MAX_RETRY_WAIT,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
) -> tuple[list[str], dict[str, Any]]:
    if not 1 <= max_attempts <= MAX_ALLOWED_ATTEMPTS:
        raise ValueError(f"max-attempts 必须在 1 到 {MAX_ALLOWED_ATTEMPTS} 之间")
    if max_retry_wait < 0:
        raise ValueError("max-retry-wait 不能为负数")
    payload = build_payload(
        profile,
        candidate,
        prompt,
        expected,
        temperature=temperature,
        max_tokens_limit=max_tokens_limit,
    )
    estimated_input_tokens = estimate_input_tokens(payload)
    max_output_tokens = int(payload["max_tokens"])
    key = payload_hash(payload)
    cache_file = cache_dir / f"{key}.json" if cache_dir is not None else None
    if cache_file is not None:
        cached = _read_cached_response(cache_file, payload)
        if cached is not None:
            try:
                translations, meta = _validate_response(cached, expected)
            except ResponseIntegrityError:
                # A stale/corrupt cache must never suppress a fresh validated call.
                pass
            else:
                meta["cache_hit"] = True
                meta["request_count"] = 0
                meta["estimated_input_tokens"] = estimated_input_tokens
                meta["max_output_tokens"] = max_output_tokens
                return translations, meta

    endpoint = f"{profile['base_url']}/chat/completions"
    for attempt in range(1, max_attempts + 1):
        if budget is not None:
            budget.reserve(estimated_input_tokens, max_output_tokens)
        try:
            response = client.post(
                endpoint,
                headers={"Authorization": f"Bearer {profile['api_key']}"},
                json=payload,
                timeout=180,
            )
        except httpx.TransportError:
            if attempt >= max_attempts:
                raise
            time.sleep(min(max_retry_wait, float(2 ** (attempt - 1))))
            continue

        status = response.status_code
        if status == 429 or status >= 500:
            if attempt >= max_attempts:
                response.raise_for_status()
            time.sleep(_retry_delay(response, attempt, max_retry_wait))
            continue
        if status >= 400:
            response.raise_for_status()
        try:
            data = response.json()
        except (ValueError, json.JSONDecodeError) as exc:
            raise ResponseIntegrityError("响应 JSON 异常") from exc
        translations, meta = _validate_response(data, expected)
        if cache_file is not None:
            _atomic_json_write(cache_file, {"payload_sha256": key, "response": data})
        meta["cache_hit"] = False
        meta["request_count"] = attempt
        meta["estimated_input_tokens"] = estimated_input_tokens
        meta["max_output_tokens"] = max_output_tokens
        return translations, meta
    raise RuntimeError("DeepSeek 请求未完成")


def write_srt(blocks: list[SrtBlock], translations: list[str], output: Path) -> None:
    if len(blocks) != len(translations):
        raise ValueError("译文条数与字幕条数不一致")
    parts = [
        f"{block.index}\n{block.start} --> {block.end}\n{translation.strip()}\n"
        for block, translation in zip(blocks, translations)
    ]
    _atomic_text_write(output, "\n".join(parts))


def run_candidate(
    client: httpx.Client,
    profile: dict[str, str],
    blocks: list[SrtBlock],
    candidate: Candidate,
    output_dir: Path,
    batch_size: int,
    context_before: int,
    context_after: int,
    *,
    scene_gap_seconds: float = 30.0,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens_limit: int = DEFAULT_MAX_TOKENS,
    budget: RequestBudget | None = None,
    max_retry_wait: float = DEFAULT_MAX_RETRY_WAIT,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
) -> dict[str, Any]:
    translations: list[str] = []
    usage_total: dict[str, int] = {}
    batches = iter_batches(
        blocks,
        batch_size,
        context_before,
        context_after,
        scene_gap_seconds,
    )
    cache_dir = output_dir / "request_cache"
    t0 = time.monotonic()
    requests_made = 0
    cache_hits = 0
    estimated_input_tokens = 0
    max_output_tokens = 0
    for batch_index, (batch, before, after) in enumerate(batches, start=1):
        prompt = build_user_prompt(
            batch,
            candidate,
            before if candidate.use_context else [],
            after if candidate.use_context else [],
        )
        translated, meta = call_deepseek(
            client,
            profile,
            candidate,
            prompt,
            batch_index,
            len(batches),
            len(batch),
            temperature=temperature,
            max_tokens_limit=max_tokens_limit,
            cache_dir=cache_dir,
            budget=budget,
            max_retry_wait=max_retry_wait,
            max_attempts=max_attempts,
        )
        translations.extend(translated)
        requests_made += int(meta.get("request_count", 0))
        cache_hits += int(bool(meta.get("cache_hit")))
        estimated_input_tokens += int(meta.get("estimated_input_tokens", 0))
        max_output_tokens += int(meta.get("max_output_tokens", 0))
        for key, value in (meta.get("usage") or {}).items():
            if isinstance(value, int):
                usage_total[key] = usage_total.get(key, 0) + value
    elapsed = round(time.monotonic() - t0, 2)
    output_path = output_dir / f"{candidate.key}_zh.srt"
    write_srt(blocks, translations, output_path)
    stats = quality_stats(blocks, translations)
    return {
        "key": candidate.key,
        "name": candidate.name,
        "elapsed_seconds": elapsed,
        "usage": usage_total,
        "stats": stats,
        "request_count": requests_made,
        "cache_hits": cache_hits,
        "batch_count": len(batches),
        "logical_requests": len(batches),
        "estimated_input_tokens": estimated_input_tokens,
        "max_output_tokens": max_output_tokens,
        "worst_case_reserved_upper_bound": (estimated_input_tokens + max_output_tokens) * max_attempts,
    }


def ensure_output_dir(path: Path) -> Path:
    cache_root = (ROOT / "cache").resolve()
    resolved = path.resolve()
    if not resolved.is_relative_to(cache_root):
        raise ValueError("输出目录必须位于仓库 cache/ 下")
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def ensure_input_path(path: Path) -> Path:
    cache_root = (ROOT / "cache").resolve()
    try:
        resolved = path.resolve(strict=True)
    except OSError as exc:
        raise ValueError("输入 SRT 不可用") from exc
    if not resolved.is_file() or not resolved.is_relative_to(cache_root):
        raise ValueError("输入 SRT 必须位于仓库 cache/ 下")
    return resolved


def candidate_hash(candidate: Candidate) -> str:
    value = {
        "key": candidate.key,
        "system_prompt": candidate.system_prompt,
        "user_instructions": candidate.user_instructions,
        "use_context": candidate.use_context,
    }
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def build_dry_run_report(
    blocks: list[SrtBlock],
    candidates: list[Candidate],
    *,
    batch_size: int,
    context_before: int,
    context_after: int,
    scene_gap_seconds: float,
    temperature: float,
    max_tokens_limit: int,
    max_requests: int | None,
    max_total_tokens: int | None,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
) -> dict[str, Any]:
    request_count = 0
    prompt_chars = 0
    max_request_tokens = 0
    aggregate_input_tokens = 0
    aggregate_max_output_tokens = 0
    dry_profile = {"model": "dry-run"}
    for candidate in candidates:
        batches = iter_batches(blocks, batch_size, context_before, context_after, scene_gap_seconds)
        for batch, before, after in batches:
            prompt = build_user_prompt(
                batch,
                candidate,
                before if candidate.use_context else [],
                after if candidate.use_context else [],
            )
            request_count += 1
            prompt_chars += len(prompt)
            payload = build_payload(
                dry_profile,
                candidate,
                prompt,
                len(batch),
                temperature=temperature,
                max_tokens_limit=max_tokens_limit,
            )
            input_tokens = estimate_input_tokens(payload)
            output_tokens = int(payload["max_tokens"])
            aggregate_input_tokens += input_tokens
            aggregate_max_output_tokens += output_tokens
            max_request_tokens = max(max_request_tokens, output_tokens)
    worst_case_network_attempts = request_count * max_attempts
    return {
        "dry_run": True,
        "candidates": [
            {"key": candidate.key, "name": candidate.name, "hash": candidate_hash(candidate)}
            for candidate in candidates
        ],
        "request_count": request_count,
        "logical_requests": request_count,
        "worst_case_network_attempts": worst_case_network_attempts,
        "aggregate_prompt_char_estimate": prompt_chars,
        "aggregate_estimated_input_tokens": aggregate_input_tokens,
        "aggregate_max_output_tokens": aggregate_max_output_tokens,
        "aggregate_reserved_upper_bound": (
            aggregate_input_tokens + aggregate_max_output_tokens
        ) * max_attempts,
        "max_request_tokens": max_request_tokens,
        "max_attempts": max_attempts,
        "max_requests": max_requests,
        "max_total_tokens": max_total_tokens,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("srt", type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "cache" / "prompt_abtest")
    parser.add_argument("--batch-size", type=int, default=96, help="每批条数；0 或负数表示每个场景一次请求")
    parser.add_argument("--context-before", type=int, default=3)
    parser.add_argument("--context-after", type=int, default=1)
    parser.add_argument("--scene-gap-seconds", type=float, default=30.0)
    parser.add_argument("--candidates", default="raw,subtitle,context")
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument(
        "--max-tokens", "--max-token-limit", "--max-tokens-limit", "--max-tokens-per-request",
        dest="max_tokens_limit", type=int, default=DEFAULT_MAX_TOKENS,
    )
    parser.add_argument("--max-requests", type=int, default=None)
    parser.add_argument("--max-total-tokens", type=int, default=None)
    parser.add_argument("--max-retry-wait", type=float, default=DEFAULT_MAX_RETRY_WAIT)
    parser.add_argument("--max-attempts", type=int, default=DEFAULT_MAX_ATTEMPTS)
    parser.add_argument("--execute", action="store_true", help="确认后才执行网络请求")
    args = parser.parse_args()

    input_path = ensure_input_path(args.srt)
    blocks = parse_srt(input_path)
    output_dir = ensure_output_dir(args.output_dir)
    selected = {item.strip() for item in args.candidates.split(",") if item.strip()}
    candidates = [item for item in CANDIDATES if item.key in selected]
    if not candidates:
        raise ValueError("没有选中的候选方案")
    if args.temperature < 0:
        raise ValueError("temperature 不能为负数")
    if args.max_requests is not None and args.max_requests < 0:
        raise ValueError("max-requests 不能为负数")
    if args.max_total_tokens is not None and args.max_total_tokens < 0:
        raise ValueError("max-total-tokens 不能为负数")
    if args.max_retry_wait < 0:
        raise ValueError("max-retry-wait 不能为负数")
    if not 1 <= args.max_attempts <= MAX_ALLOWED_ATTEMPTS:
        raise ValueError(f"max-attempts 必须在 1 到 {MAX_ALLOWED_ATTEMPTS} 之间")

    if not args.execute:
        report = build_dry_run_report(
            blocks,
            candidates,
            batch_size=args.batch_size,
            context_before=args.context_before,
            context_after=args.context_after,
            scene_gap_seconds=args.scene_gap_seconds,
            temperature=args.temperature,
            max_tokens_limit=args.max_tokens_limit,
            max_requests=args.max_requests,
            max_total_tokens=args.max_total_tokens,
            max_attempts=args.max_attempts,
        )
        _atomic_json_write(output_dir / "report.json", report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    profile = load_deepseek_profile()
    budget = RequestBudget(args.max_requests, args.max_total_tokens)
    report: list[dict[str, Any]] = []
    with httpx.Client() as client:
        for candidate in candidates:
            result = run_candidate(
                client,
                profile,
                blocks,
                candidate,
                output_dir,
                args.batch_size,
                args.context_before,
                args.context_after,
                scene_gap_seconds=args.scene_gap_seconds,
                temperature=args.temperature,
                max_tokens_limit=args.max_tokens_limit,
                budget=budget,
                max_retry_wait=args.max_retry_wait,
                max_attempts=args.max_attempts,
            )
            result["hash"] = candidate_hash(candidate)
            report.append(result)
            print(json.dumps({
                "key": result["key"],
                "hash": result["hash"],
                "request_count": result["request_count"],
                "cache_hits": result["cache_hits"],
            }, ensure_ascii=False))

    safe_report = {
        "dry_run": False,
        "candidates": report,
        "requests_made": budget.requests_made,
        "reserved_input_tokens": budget.reserved_input_tokens,
        "reserved_output_tokens": budget.reserved_output_tokens,
        "reserved_tokens": budget.reserved_tokens,
        "max_requests": args.max_requests,
        "max_total_tokens": args.max_total_tokens,
        "max_attempts": args.max_attempts,
    }
    _atomic_json_write(output_dir / "report.json", safe_report)


if __name__ == "__main__":
    main()
