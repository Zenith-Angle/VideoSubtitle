from __future__ import annotations

import re
from pathlib import Path

from video_subtitle.domain.models import SubtitleSegment
from video_subtitle.utils.file_utils import atomic_write_text


SRT_BLOCK_RE = re.compile(
    r"(?P<index>\d+)\s*\n(?P<start>\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*(?P<end>\d{2}:\d{2}:\d{2},\d{3})\s*\n(?P<text>.*?)(?=\n\s*\n|\Z)",
    re.S,
)

def parse_timestamp(value: str) -> float:
    hours, minutes, rest = value.split(":")
    seconds, millis = rest.split(",")
    if not 0 <= int(minutes) < 60 or not 0 <= int(seconds) < 60 or not 0 <= int(millis) < 1000:
        raise ValueError("字幕时间格式无效")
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
        text = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
        if SRT_BLOCK_RE.sub("", text.strip()).strip():
            raise ValueError(f"SRT 包含无法解析的内容，不能只翻译其中的部分字幕: {path}")
        requested_language = str(source_lang or "").strip().lower().replace("_", "-")
        explicit_language = source_lang if requested_language not in {"", "auto", "unknown"} else None
        segments: list[SubtitleSegment] = []
        for match in SRT_BLOCK_RE.finditer(text.strip()):
            content = re.sub(r"\s+", " ", match.group("text").strip())
            start, end = parse_timestamp(match.group("start")), parse_timestamp(match.group("end"))
            if not content or end <= start:
                raise ValueError(f"SRT 字幕文本或时间无效: {path}")
            segments.append(
                SubtitleSegment(
                    index=len(segments) + 1,
                    start=start,
                    end=end,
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
