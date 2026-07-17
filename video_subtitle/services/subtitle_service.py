from __future__ import annotations

import re
from dataclasses import replace
from math import ceil
from pathlib import Path

from video_subtitle.domain.models import SubtitleSegment
from video_subtitle.utils.file_utils import atomic_write_text


SRT_BLOCK_RE = re.compile(
    r"(?P<index>\d+)\s*\n(?P<start>\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*(?P<end>\d{2}:\d{2}:\d{2},\d{3})\s*\n(?P<text>.*?)(?=\n\s*\n|\Z)",
    re.S,
)

MIN_SEGMENT_DURATION = 0.5
MAX_SEGMENT_DURATION = 7.0
MIN_TIMELINE_GAP = 0.02
SHORT_MERGE_MAX_GAP = 0.35
SHORT_TEXT_DURATION_CAPS = ((1, 2.0), (2, 2.5), (4, 3.5))


def parse_timestamp(value: str) -> float:
    hours, minutes, rest = value.split(":")
    seconds, millis = rest.split(",")
    return (
        int(hours) * 3600
        + int(minutes) * 60
        + int(seconds)
        + int(millis) / 1000
    )


def format_timestamp(value: float) -> str:
    value = max(0.0, value)
    millis_total = int(round(value * 1000))
    hours, rem = divmod(millis_total, 3600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


class SubtitleService:
    def parse_srt(self, path: Path, source_lang: str | None = None) -> list[SubtitleSegment]:
        text = path.read_text(encoding="utf-8-sig")
        requested_language = str(source_lang or "").strip().lower().replace("_", "-")
        explicit_language = source_lang if requested_language not in {"", "auto", "unknown"} else None
        segments: list[SubtitleSegment] = []
        for match in SRT_BLOCK_RE.finditer(text.strip()):
            content = re.sub(r"\s+", " ", match.group("text").strip())
            segments.append(
                SubtitleSegment(
                    index=len(segments) + 1,
                    start=parse_timestamp(match.group("start")),
                    end=parse_timestamp(match.group("end")),
                    text=content,
                    language=explicit_language or "auto",
                )
            )
        if not segments:
            raise ValueError(f"SRT 文件无法解析或没有字幕段: {path}")
        language = explicit_language or self.detect_language(segments)
        for segment in segments:
            segment.language = language
        return segments

    def detect_language(self, segments: list[SubtitleSegment]) -> str:
        sample = "\n".join(segment.text for segment in segments[:20])
        if re.search(r"[\u3040-\u30ff]", sample):
            return "ja"
        if re.search(r"[\uac00-\ud7af]", sample):
            return "ko"
        if re.search(r"[\u4e00-\u9fff]", sample):
            return "zh"
        if re.search(r"[A-Za-z]", sample):
            return "en"
        return "auto"

    def normalize_segments(self, segments: list[SubtitleSegment]) -> list[SubtitleSegment]:
        if not segments:
            return []
        merged: list[SubtitleSegment] = []
        index = 0
        while index < len(segments):
            segment = segments[index]
            duration = segment.end - segment.start
            if (
                merged
                and duration < MIN_SEGMENT_DURATION
                and segment.start - merged[-1].end <= SHORT_MERGE_MAX_GAP
            ):
                # 过短片段通常是 ASR 切分抖动，只在时间上足够贴近时向前合并，避免跨长静音误拉长字幕。
                merged[-1].end = segment.end
                merged[-1].text = f"{merged[-1].text} {segment.text}".strip()
                merged[-1].source_ids = tuple(dict.fromkeys((*merged[-1].source_ids, *segment.source_ids)))
                index += 1
                continue
            if (
                duration < MIN_SEGMENT_DURATION
                and index + 1 < len(segments)
                and segments[index + 1].start - segment.end <= SHORT_MERGE_MAX_GAP
            ):
                # 开头短片段没有前文可合并时，向后合并后再交给长段拆分逻辑处理。
                next_segment = segments[index + 1]
                merged.append(
                    SubtitleSegment(
                        index=segment.index,
                        start=segment.start,
                        end=next_segment.end,
                        text=f"{segment.text} {next_segment.text}".strip(),
                        language=segment.language,
                        source_ids=tuple(dict.fromkeys((*segment.source_ids, *next_segment.source_ids))),
                    )
                )
                index += 2
                continue
            merged.append(segment)
            index += 1

        normalized: list[SubtitleSegment] = []
        for segment in merged:
            normalized.extend(self._split_long_segment(segment))

        for idx, segment in enumerate(normalized, start=1):
            segment.index = idx
            if idx < len(normalized):
                next_segment = normalized[idx]
                latest_end = max(segment.start, next_segment.start - MIN_TIMELINE_GAP)
                if segment.end - segment.start < MIN_SEGMENT_DURATION and segment.start + MIN_SEGMENT_DURATION <= latest_end:
                    segment.end = segment.start + MIN_SEGMENT_DURATION
                if next_segment.start - segment.end < MIN_TIMELINE_GAP:
                    segment.end = latest_end
            elif segment.end - segment.start < MIN_SEGMENT_DURATION:
                segment.end = segment.start + MIN_SEGMENT_DURATION
            duration_cap = self._short_text_duration_cap(segment.text)
            if duration_cap is not None and segment.end - segment.start > duration_cap:
                # 极短对白和语气词不应仅因为 ASR 给出宽时间窗就长期占据画面。
                # 缩短后留下空白，不借用下一条字幕的时间，也不移动其入点。
                segment.end = segment.start + duration_cap
            if segment.end - segment.start > MAX_SEGMENT_DURATION:
                segment.end = segment.start + MAX_SEGMENT_DURATION
        return normalized

    def conservative_segments(self, segments: list[SubtitleSegment]) -> list[SubtitleSegment]:
        """Preserve ASR text and timing, splitting only objectively long cues."""

        result: list[SubtitleSegment] = []
        for segment in segments:
            result.extend(self._split_long_segment(replace(segment)))
        for index, segment in enumerate(result, start=1):
            segment.index = index
        return result

    def basic_segments(self, segments: list[SubtitleSegment]) -> list[SubtitleSegment]:
        """Merge safely adjacent short cues and split objectively long cues."""

        working = [replace(segment) for segment in segments]
        for segment in working:
            if segment.end <= segment.start:
                raise ValueError("字幕时间轴必须为正时长")
        if any(current.start < previous.start for previous, current in zip(working, working[1:])):
            raise ValueError("字幕时间轴必须按开始时间排序")

        while True:
            merged: list[SubtitleSegment] = []
            changed = False
            index = 0
            while index < len(working):
                segment = working[index]
                duration = segment.end - segment.start
                previous = merged[-1] if merged else None
                previous_gap = segment.start - previous.end if previous else None
                if (
                    duration < MIN_SEGMENT_DURATION
                    and previous is not None
                    and previous_gap is not None
                    and 0 <= previous_gap <= SHORT_MERGE_MAX_GAP
                ):
                    previous.end = segment.end
                    previous.text = f"{previous.text} {segment.text}".strip()
                    previous.translation = f"{previous.translation} {segment.translation}".strip()
                    previous.source_ids = tuple(dict.fromkeys((*previous.source_ids, *segment.source_ids)))
                    changed = True
                    index += 1
                    continue

                next_segment = working[index + 1] if index + 1 < len(working) else None
                next_gap = next_segment.start - segment.end if next_segment else None
                if (
                    duration < MIN_SEGMENT_DURATION
                    and next_segment is not None
                    and next_gap is not None
                    and 0 <= next_gap <= SHORT_MERGE_MAX_GAP
                ):
                    merged.append(
                        SubtitleSegment(
                            index=segment.index,
                            start=segment.start,
                            end=next_segment.end,
                            text=f"{segment.text} {next_segment.text}".strip(),
                            language=segment.language,
                            translation=f"{segment.translation} {next_segment.translation}".strip(),
                            source_ids=tuple(dict.fromkeys((*segment.source_ids, *next_segment.source_ids))),
                        )
                    )
                    changed = True
                    index += 2
                    continue
                merged.append(segment)
                index += 1
            working = merged
            if not changed:
                break

        result: list[SubtitleSegment] = []
        for segment in working:
            result.extend(self._split_long_segment(segment))
        for index, segment in enumerate(result, start=1):
            segment.index = index
            if segment.end <= segment.start:
                raise ValueError("字幕整理产生了无效时长")
        if any(current.start < previous.end for previous, current in zip(result, result[1:])):
            raise ValueError("字幕整理不能产生重叠时间轴")
        return result

    def _short_text_duration_cap(self, text: str) -> float | None:
        compact = re.sub(r"\s+", "", text.strip())
        if not compact:
            return MIN_SEGMENT_DURATION
        content = re.sub(r"[\W_]+", "", compact, flags=re.UNICODE)
        length = len(content) or len(compact)
        for max_length, cap in SHORT_TEXT_DURATION_CAPS:
            if length <= max_length:
                # 明确拖音可略长，但仍避免一个语气词占满 7 秒上限。
                return cap + (0.75 if re.search(r"[ー—…]{1,}$", compact) else 0.0)
        return None

    def cleaned_srt_path(self, subtitle_path: Path) -> Path:
        return subtitle_path.with_name(f"{subtitle_path.stem}.cleaned{subtitle_path.suffix}")

    def _split_long_segment(self, segment: SubtitleSegment) -> list[SubtitleSegment]:
        duration = max(0.0, segment.end - segment.start)
        if duration <= MAX_SEGMENT_DURATION:
            return [segment]
        parts_count = max(2, ceil(duration / MAX_SEGMENT_DURATION))
        text_parts = self._split_text(segment.text, parts_count)
        # Very short text cannot always be divided into the requested number of
        # non-empty parts. Cap each available part instead of leaving an
        # objectively overlong cue or duplicating text to fill the timeline.
        slice_duration = min(MAX_SEGMENT_DURATION, duration / len(text_parts))
        result: list[SubtitleSegment] = []
        for offset, text in enumerate(text_parts):
            # 长段拆分只改变时间轴和文本归属，不改变识别语言；后续统一重新编号。
            start = segment.start + slice_duration * offset
            end = segment.start + slice_duration * (offset + 1)
            result.append(
                SubtitleSegment(
                    index=segment.index,
                    start=start,
                    end=end,
                    text=text,
                    language=segment.language,
                    translation=segment.translation,
                    source_ids=segment.source_ids,
                )
            )
        return result

    def _split_text(self, text: str, parts_count: int) -> list[str]:
        clean = re.sub(r"\s+", " ", text.strip())
        if not clean:
            return [clean]

        clauses = self._natural_clauses(clean)
        if len(clauses) >= parts_count:
            return self._balance_clauses(clauses, parts_count)
        return self._split_by_length(clean, parts_count)

    def _natural_clauses(self, text: str) -> list[str]:
        strong_matches = re.findall(r".+?(?:[。！？!?；;]|(?<=\.)\s+|$)", text)
        strong = [item.strip() for item in strong_matches if item.strip()]
        if len(strong) > 1:
            return strong
        weak_matches = re.findall(r".+?(?:[、，,：:]|$)", text)
        return [item.strip() for item in weak_matches if item.strip()]

    def _balance_clauses(self, clauses: list[str], parts_count: int) -> list[str]:
        target = max(1, ceil(sum(len(item) for item in clauses) / parts_count))
        parts: list[str] = []
        current: list[str] = []
        current_len = 0
        for clause in clauses:
            if current and len(parts) < parts_count - 1 and current_len + len(clause) > target:
                parts.append(" ".join(current).strip())
                current = []
                current_len = 0
            current.append(clause)
            current_len += len(clause)
        if current:
            parts.append(" ".join(current).strip())
        while len(parts) < parts_count and any(len(part) > 1 for part in parts):
            longest_index = max(range(len(parts)), key=lambda idx: len(parts[idx]))
            longest = parts.pop(longest_index)
            split_parts = self._split_by_length(longest, 2)
            parts[longest_index:longest_index] = split_parts
        return [part for part in parts if part]

    def _split_by_length(self, text: str, parts_count: int) -> list[str]:
        chars = list(text)
        size = max(1, ceil(len(chars) / parts_count))
        parts = ["".join(chars[i : i + size]).strip() for i in range(0, len(chars), size)]
        return [part for part in parts if part]

    def to_srt(self, segments: list[SubtitleSegment], translated: bool = False) -> str:
        blocks: list[str] = []
        for idx, segment in enumerate(segments, start=1):
            text = segment.translation if translated else segment.text
            blocks.append(
                "\n".join(
                    [
                        str(idx),
                        f"{format_timestamp(segment.start)} --> {format_timestamp(segment.end)}",
                        text.strip(),
                    ]
                )
            )
        return "\n\n".join(blocks) + "\n"

    def write_srt(self, path: Path, segments: list[SubtitleSegment], translated: bool = False) -> None:
        atomic_write_text(path, self.to_srt(segments, translated=translated))
