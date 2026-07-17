"""Compare raw ASR SRT outputs without exposing subtitle content.

The input paths and output path are restricted to ``<repo>/cache``.  The JSON
result contains only caller-provided candidate labels, source hashes and
aggregate numbers; neither source paths nor cue text are ever included.

The character-level 8-gram metric is defined over each cue independently
(grams do not cross cue boundaries), after Unicode NFKC normalization,
case-folding and removal of all whitespace.  Homogeneous grams such as
``ああああああああ`` are excluded so a natural repeated character is not
treated as a repeated phrase.  The repetition rate is the fraction of all
eligible gram occurrences whose gram occurs at least twice.  The top count is
the largest frequency of one eligible gram.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import unicodedata
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
TIMESTAMP_RE = re.compile(
    r"^(?P<hours>\d{2,}):(?P<minutes>\d{2}):(?P<seconds>\d{2}),(?P<millis>\d{3})$"
)
TIMING_RE = re.compile(
    r"^(?P<start>\d{2,}:\d{2}:\d{2},\d{3})\s+-->\s+"
    r"(?P<end>\d{2,}:\d{2}:\d{2},\d{3})$"
)
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
GIT_HEAD_RE = re.compile(r"^[0-9a-f]{40}(?:[0-9a-f]{24})?$")
NGRAM_SIZE = 8


class CompareError(ValueError):
    """An expected, privacy-safe comparison failure."""


@dataclass(frozen=True)
class Cue:
    index: int
    start_ms: int
    end_ms: int
    text: str

    @property
    def start(self) -> float:
        return self.start_ms / 1000.0

    @property
    def end(self) -> float:
        return self.end_ms / 1000.0


def _timestamp_ms(value: str) -> int:
    match = TIMESTAMP_RE.fullmatch(value)
    if match is None:
        raise CompareError("invalid SRT timestamp")
    minutes = int(match.group("minutes"))
    seconds = int(match.group("seconds"))
    if minutes >= 60 or seconds >= 60:
        raise CompareError("invalid SRT timestamp")
    return (
        (int(match.group("hours")) * 60 + minutes) * 60 + seconds
    ) * 1000 + int(match.group("millis"))


def parse_srt_text(content: str) -> list[Cue]:
    """Parse every SRT block and reject malformed or silently skipped input."""

    if not isinstance(content, str):
        raise CompareError("invalid SRT content")
    normalized = content.replace("\r\n", "\n").replace("\r", "\n")
    if not normalized.strip():
        raise CompareError("empty SRT")
    blocks = re.split(r"\n[ \t]*\n", normalized.strip("\n"))
    cues: list[Cue] = []
    expected_index = 1
    for block_number, block in enumerate(blocks, start=1):
        lines = block.split("\n")
        if len(lines) < 3:
            raise CompareError("malformed SRT block")
        index_line = lines[0].strip()
        if re.fullmatch(r"[0-9]+", index_line) is None:
            raise CompareError("invalid SRT cue id")
        index = int(index_line)
        if index != expected_index:
            raise CompareError("SRT cue ids are not sequential")
        timing = TIMING_RE.fullmatch(lines[1].strip())
        if timing is None:
            raise CompareError("invalid SRT timing")
        start_ms = _timestamp_ms(timing.group("start"))
        end_ms = _timestamp_ms(timing.group("end"))
        if start_ms >= end_ms:
            raise CompareError("non-positive SRT interval")
        text_lines = lines[2:]
        if not any(line.strip() for line in text_lines):
            raise CompareError("empty SRT cue text")
        # A cue-like line inside a block means the required blank separator
        # was missing; otherwise a parser could silently skip source content.
        for position, line in enumerate(text_lines[:-1]):
            if re.fullmatch(r"[0-9]+", line.strip()) and TIMING_RE.fullmatch(
                text_lines[position + 1].strip()
            ):
                raise CompareError("missing SRT block separator")
        cues.append(Cue(index, start_ms, end_ms, "\n".join(text_lines)))
        expected_index += 1
    return cues


def _cache_root(repo_root: Path) -> Path:
    root = Path(repo_root).expanduser().resolve(strict=False)
    cache = root / "cache"
    try:
        resolved_cache = cache.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise CompareError("cache is unavailable") from exc
    if not resolved_cache.is_dir() or resolved_cache == root or root not in resolved_cache.parents:
        raise CompareError("cache is unavailable")
    return resolved_cache


def _resolve_cache_path(path: Path | str, *, repo_root: Path, must_exist: bool) -> Path:
    """Resolve a path while rejecting lexical and symlink escapes."""

    cache = _cache_root(repo_root)
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = Path(repo_root).expanduser().resolve(strict=False) / candidate
    candidate = candidate.resolve(strict=False)
    if candidate == cache or cache not in candidate.parents:
        raise CompareError("path is outside repository cache")
    try:
        parent = candidate.parent.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise CompareError("path is unavailable") from exc
    if parent == cache or cache not in parent.parents:
        # A direct cache child is valid; the condition above only rejects the
        # cache itself, handled before resolving the parent.
        if parent != cache:
            raise CompareError("path is outside repository cache")
    if must_exist:
        try:
            resolved = candidate.resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise CompareError("path is unavailable") from exc
        if resolved == cache or cache not in resolved.parents or not resolved.is_file():
            raise CompareError("source SRT is unavailable")
        return resolved
    if candidate.exists() or candidate.is_symlink():
        try:
            resolved = candidate.resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise CompareError("output is unavailable") from exc
        if resolved == cache or cache not in resolved.parents:
            raise CompareError("output is outside repository cache")
    if not parent.is_dir():
        raise CompareError("output directory is unavailable")
    return candidate


def _read_srt(path: Path, *, repo_root: Path) -> tuple[list[Cue], bytes]:
    source = _resolve_cache_path(path, repo_root=repo_root, must_exist=True)
    try:
        raw = source.read_bytes()
    except (OSError, ValueError) as exc:
        raise CompareError("source SRT is unavailable") from exc
    try:
        content = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise CompareError("source SRT is not valid UTF-8") from exc
    return parse_srt_text(content), raw


def parse_srt(path: Path | str, *, repo_root: Path = REPO_ROOT) -> tuple[list[Cue], bytes]:
    """Read a cache-contained UTF-8 SRT and return cues plus original bytes."""

    return _read_srt(Path(path), repo_root=Path(repo_root))


def _compact_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return "".join(character for character in normalized if not character.isspace())


def _percentile(values: Sequence[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return round(ordered[lower], 6)
    weight = position - lower
    return round(ordered[lower] + (ordered[upper] - ordered[lower]) * weight, 6)


def _stats(
    values: Sequence[float], *, include_min: bool = True, include_mean: bool = True
) -> dict[str, float]:
    if not values:
        result = {"p50": 0.0, "p95": 0.0, "max": 0.0}
        if include_mean:
            result["mean"] = 0.0
        if include_min:
            result["min"] = 0.0
        return result
    result = {
        "p50": _percentile(values, 0.50),
        "p95": _percentile(values, 0.95),
        "max": round(max(values), 6),
    }
    if include_mean:
        result["mean"] = round(sum(values) / len(values), 6)
    if include_min:
        result["min"] = round(min(values), 6)
    return result


def _union_seconds(cues: Sequence[Cue], media_duration: float | None) -> float:
    intervals = [(cue.start, cue.end) for cue in cues]
    if media_duration is not None:
        intervals = [
            (max(0.0, start), min(media_duration, end))
            for start, end in intervals
            if start < media_duration and end > 0
        ]
    intervals = [(start, end) for start, end in intervals if end > start]
    merged: list[tuple[float, float]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return sum(end - start for start, end in merged)


def _ngram_metrics(cues: Sequence[Cue]) -> tuple[float, int]:
    counts: Counter[str] = Counter()
    total = 0
    for cue in cues:
        compact = _compact_text(cue.text)
        for start in range(max(0, len(compact) - NGRAM_SIZE + 1)):
            gram = compact[start : start + NGRAM_SIZE]
            # A single repeated glyph (including Japanese kana) is not a
            # repeated phrase and should not inflate the degradation signal.
            if len(set(gram)) == 1:
                continue
            counts[gram] += 1
            total += 1
    repeated_occurrences = sum(count for count in counts.values() if count > 1)
    rate = repeated_occurrences / total if total else 0.0
    return round(rate, 6), max(counts.values(), default=0)


def _max_identical_character_run(cues: Sequence[Cue]) -> int:
    longest = 0
    for cue in cues:
        previous = ""
        current = 0
        for character in _compact_text(cue.text):
            if character == previous:
                current += 1
            else:
                previous = character
                current = 1
            longest = max(longest, current)
    return longest


def candidate_metrics(cues: Sequence[Cue], media_duration: float | None) -> dict[str, Any]:
    """Return aggregate-only metrics for strictly parsed cues."""

    if not cues:
        raise CompareError("SRT has no cues")
    durations = [cue.end - cue.start for cue in cues]
    # Character counts are source code points excluding whitespace.  The
    # normalized form is reserved for duplicate and n-gram signals.
    chars = [sum(1 for character in cue.text if not character.isspace()) for cue in cues]
    ordered = sorted(cues, key=lambda cue: (cue.start, cue.end, cue.index))
    overlaps = sum(
        1 for previous, current in zip(ordered, ordered[1:]) if current.start < previous.end
    )
    gaps = [
        current.start - previous.end
        for previous, current in zip(ordered, ordered[1:])
        if current.start > previous.end
    ]
    normalized_texts = [_compact_text(cue.text) for cue in cues]
    adjacent_duplicates = sum(
        1 for previous, current in zip(normalized_texts, normalized_texts[1:]) if previous == current
    )
    max_run = 1
    current_run = 1
    for previous, current in zip(normalized_texts, normalized_texts[1:]):
        current_run = current_run + 1 if current == previous else 1
        max_run = max(max_run, current_run)
    ngram_rate, ngram_top_count = _ngram_metrics(cues)
    coverage = None
    if media_duration is not None:
        coverage = round(min(1.0, max(0.0, _union_seconds(cues, media_duration) / media_duration)), 6)
    return {
        "cue_count": len(cues),
        "char_count": sum(chars),
        "duration_seconds": _stats(durations),
        "chars_per_cue": _stats([float(value) for value in chars]),
        "cues_over_7s": sum(duration > 7.0 for duration in durations),
        "over_12s": sum(duration > 12.0 for duration in durations),
        "chars_over_32": sum(value > 32 for value in chars),
        "time_overlaps": overlaps,
        "union_coverage": coverage,
        "first_start": round(ordered[0].start, 6),
        "last_end": round(max(cue.end for cue in ordered), 6),
        "gaps": _stats(gaps, include_min=False, include_mean=False),
        "normalized_exact_adjacent_duplicates": adjacent_duplicates,
        "max_consecutive_identical_cue_run": max_run,
        "char_8gram_repetition_rate": ngram_rate,
        "repeated_ngram_top_count": ngram_top_count,
        "max_identical_character_run": _max_identical_character_run(cues),
    }


def _git_head(repo_root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    value = result.stdout.strip().lower()
    return value if result.returncode == 0 and GIT_HEAD_RE.fullmatch(value) else None


def _safe_number(value: float) -> float:
    return round(float(value), 6)


def compare_asr_outputs(
    candidates: Sequence[tuple[str, Path | str]],
    *,
    media_duration: float,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Compare at least two named cache-contained SRT files."""

    if not math.isfinite(float(media_duration)) or float(media_duration) <= 0:
        raise CompareError("media duration must be positive")
    if len(candidates) < 2:
        raise CompareError("at least two candidates are required")
    names = [name for name, _ in candidates]
    if any(not isinstance(name, str) or NAME_RE.fullmatch(name) is None for name in names):
        raise CompareError("invalid candidate name")
    if len(set(names)) != len(names):
        raise CompareError("candidate names must be unique")

    candidate_records: list[dict[str, Any]] = []
    for name, path in candidates:
        try:
            cues, raw = parse_srt(path, repo_root=repo_root)
        except CompareError:
            raise
        digest = hashlib.sha256(raw).hexdigest()
        metrics = candidate_metrics(cues, float(media_duration))
        candidate_records.append(
            {
                "name": name,
                "sha256": digest,
                "bytes": len(raw),
                "metrics": metrics,
            }
        )
    candidate_records.sort(key=lambda item: item["name"])
    pairwise: list[dict[str, Any]] = []
    for position, left in enumerate(candidate_records):
        for right in candidate_records[position + 1 :]:
            left_metrics = left["metrics"]
            right_metrics = right["metrics"]
            pairwise.append(
                {
                    "left": left["name"],
                    "right": right["name"],
                    "cue_count_ratio": _safe_number(
                        left_metrics["cue_count"] / right_metrics["cue_count"]
                    ),
                    "char_count_ratio": _safe_number(
                        left_metrics["char_count"] / right_metrics["char_count"]
                    ),
                    "coverage_delta": _safe_number(
                        left_metrics["union_coverage"] - right_metrics["union_coverage"]
                    ),
                }
            )
    result: dict[str, Any] = {
        "schema": 1,
        "version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace(
            "+00:00", "Z"
        ),
        "media_duration": _safe_number(float(media_duration)),
        "candidates": candidate_records,
        "pairwise": pairwise,
    }
    head = _git_head(Path(repo_root).expanduser().resolve(strict=False))
    if head is not None:
        result["git_head"] = head
    return result


def _atomic_write_json(path: Path | str, payload: dict[str, Any], *, repo_root: Path) -> None:
    target = _resolve_cache_path(path, repo_root=repo_root, must_exist=False)
    content = json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True) + "\n"
    try:
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=".compare-asr.", suffix=".tmp", dir=str(target.parent)
        )
        temporary = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, target)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
    except (OSError, ValueError) as exc:
        raise CompareError("cannot write comparison output") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare cache-contained raw ASR SRT outputs using aggregate metrics only."
    )
    parser.add_argument(
        "--candidate",
        action="append",
        required=True,
        metavar="NAME=PATH",
        help="candidate label and UTF-8 SRT path; repeat at least twice",
    )
    parser.add_argument(
        "--media-duration",
        required=True,
        type=float,
        metavar="SECONDS",
        help="positive media duration used for union coverage",
    )
    parser.add_argument(
        "--output",
        type=Path,
        metavar="PATH",
        help="optional JSON destination under repository/cache",
    )
    return parser


def _candidate_specs(values: Iterable[str]) -> list[tuple[str, Path]]:
    specs: list[tuple[str, Path]] = []
    for value in values:
        if not isinstance(value, str):
            raise CompareError("invalid candidate")
        name, separator, raw_path = value.partition("=")
        if not separator or NAME_RE.fullmatch(name) is None or not raw_path:
            raise CompareError("invalid candidate")
        specs.append((name, Path(raw_path)))
    return specs


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
        specs = _candidate_specs(args.candidate)
        payload = compare_asr_outputs(
            specs,
            media_duration=args.media_duration,
            repo_root=REPO_ROOT,
        )
        rendered = json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True) + "\n"
        if args.output is None:
            sys.stdout.write(rendered)
        else:
            _atomic_write_json(args.output, payload, repo_root=REPO_ROOT)
    except CompareError:
        # Do not include exception text: it could contain a caller path or cue.
        sys.stderr.write("error: ASR comparison failed\n")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
