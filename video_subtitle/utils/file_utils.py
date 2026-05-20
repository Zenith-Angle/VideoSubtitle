from __future__ import annotations

import os
import re
from pathlib import Path


VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv", ".wmv"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".m4s", ".aac", ".flac", ".ogg", ".opus", ".wma", ".aiff", ".aif"}
SUBTITLE_EXTENSIONS = {".srt"}
MEDIA_EXTENSIONS = VIDEO_EXTENSIONS | AUDIO_EXTENSIONS


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(path)


def language_suffix(language: str) -> str:
    mapping = {
        "zh": "_zh",
        "cmn": "_zh",
        "en": "_eng",
        "eng": "_eng",
        "ja": "_jp",
        "jpn": "_jp",
        "jp": "_jp",
        "ko": "_ko",
        "kor": "_ko",
        "yue": "_yue",
    }
    return mapping.get((language or "auto").lower(), f"_{language}")


def original_srt_path(video_path: Path, language: str) -> Path:
    return video_path.with_name(f"{video_path.stem}{language_suffix(language)}.srt")


def chinese_srt_path(source_path: Path, input_type: str) -> Path:
    if input_type == "video":
        return source_path.with_suffix(".srt")

    stem = source_path.stem
    # 常见原文字幕命名形如 xxx_JP.srt / xxx_eng.srt，输出中文时回到视频主 stem。
    normalized = re.sub(r"(?i)(?:[_\-.](jp|ja|jpn|eng|en|ko|kor|zh|yue))$", "", stem)
    parent = source_path.parent
    for ext in MEDIA_EXTENSIONS:
        candidate = parent / f"{normalized}{ext}"
        if candidate.exists():
            return candidate.with_suffix(".srt")
    return parent / f"{normalized}.srt"


def scan_inputs(directory: Path) -> list[Path]:
    files: list[Path] = []
    for path in directory.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() in MEDIA_EXTENSIONS | SUBTITLE_EXTENSIONS:
            files.append(path)
    return sorted(files)


def should_skip_video(path: Path) -> bool:
    if path.with_suffix(".srt").exists():
        return True
    pattern = f"{path.stem}_*.srt"
    return any(path.parent.glob(pattern))
