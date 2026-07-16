from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from video_subtitle.services.subtitle_service import SRT_BLOCK_RE, parse_timestamp


TERMINAL_PUNCTUATION = re.compile(r"[。！？!?…ー—]$")
PUNCTUATION_ONLY = re.compile(r"^[\W_]+$", re.UNICODE)
KANA = re.compile(r"[\u3040-\u30ff]")


@dataclass(frozen=True)
class SubtitleQualityMetrics:
    cue_count: int
    short_text_long_duration: int
    fragmented_run_count: int
    fragmented_cue_count: int
    punctuation_only_cues: int
    overlaps: int
    invalid_durations: int
    reading_speed_violations: int
    line_length_violations: int
    kana_residue_cues: int


@dataclass(frozen=True)
class QualityCue:
    start: float
    end: float
    text: str


def _read_cues(path: Path) -> list[QualityCue]:
    content = path.read_text(encoding="utf-8-sig")
    return [
        QualityCue(
            start=parse_timestamp(match.group("start")),
            end=parse_timestamp(match.group("end")),
            text=match.group("text").strip(),
        )
        for match in SRT_BLOCK_RE.finditer(content.strip())
    ]


def _compact_length(text: str) -> int:
    return len(re.sub(r"\s+", "", text))


def evaluate(path: Path, *, target_language: str = "zh") -> SubtitleQualityMetrics:
    segments = _read_cues(path)
    if not segments:
        raise ValueError(f"SRT 文件无法解析或没有字幕段: {path}")
    fragmented_runs = 0
    fragmented_cues = 0
    current_run = 0
    overlaps = 0
    reading_speed_violations = 0
    line_length_violations = 0

    for index, segment in enumerate(segments):
        duration = segment.end - segment.start
        length = _compact_length(segment.text)
        if index and segment.start < segments[index - 1].end:
            overlaps += 1
        if duration > 0 and target_language.startswith("zh") and length / duration > 9:
            reading_speed_violations += 1
        max_line_length = 16 if target_language.startswith("zh") else 13 if target_language.startswith("ja") else 42
        if any(_compact_length(line) > max_line_length for line in segment.text.splitlines()):
            line_length_violations += 1

        gap_ok = index == 0 or segment.start - segments[index - 1].end <= 0.05
        suspicious = length <= 4 and duration >= 3 and not TERMINAL_PUNCTUATION.search(segment.text.strip())
        if suspicious and gap_ok:
            current_run += 1
        else:
            if current_run >= 3:
                fragmented_runs += 1
                fragmented_cues += current_run
            current_run = 1 if suspicious else 0
    if current_run >= 3:
        fragmented_runs += 1
        fragmented_cues += current_run

    return SubtitleQualityMetrics(
        cue_count=len(segments),
        short_text_long_duration=sum(
            _compact_length(item.text) <= 2 and item.end - item.start >= 3 for item in segments
        ),
        fragmented_run_count=fragmented_runs,
        fragmented_cue_count=fragmented_cues,
        punctuation_only_cues=sum(bool(PUNCTUATION_ONLY.fullmatch(item.text.strip())) for item in segments),
        overlaps=overlaps,
        invalid_durations=sum(item.end <= item.start for item in segments),
        reading_speed_violations=reading_speed_violations,
        line_length_violations=line_length_violations,
        kana_residue_cues=sum(bool(KANA.search(item.text)) for item in segments) if target_language.startswith("zh") else 0,
    )


def regressions(baseline: SubtitleQualityMetrics, candidate: SubtitleQualityMetrics) -> list[str]:
    lower_is_better = (
        "short_text_long_duration",
        "fragmented_cue_count",
        "punctuation_only_cues",
        "overlaps",
        "invalid_durations",
        "reading_speed_violations",
        "line_length_violations",
        "kana_residue_cues",
    )
    return [
        f"{name}: {getattr(baseline, name)} -> {getattr(candidate, name)}"
        for name in lower_is_better
        if getattr(candidate, name) > getattr(baseline, name)
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate film-subtitle segmentation and timing quality")
    parser.add_argument("subtitle", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--target-language", default="zh")
    parser.add_argument("--fail-if-worse", action="store_true")
    args = parser.parse_args()

    candidate = evaluate(args.subtitle, target_language=args.target_language)
    payload: dict[str, object] = {"subtitle": str(args.subtitle), "metrics": asdict(candidate)}
    exit_code = 0
    if args.baseline:
        baseline = evaluate(args.baseline, target_language=args.target_language)
        issues = regressions(baseline, candidate)
        payload.update({"baseline": str(args.baseline), "baseline_metrics": asdict(baseline), "regressions": issues})
        if issues and args.fail_if_worse:
            exit_code = 1
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
