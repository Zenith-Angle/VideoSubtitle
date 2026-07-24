from __future__ import annotations

import os
import re
import hashlib
import json
import unicodedata
import uuid
from pathlib import Path
from typing import Iterable


VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv", ".wmv"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".m4s", ".aac", ".flac", ".ogg", ".opus", ".wma", ".aiff", ".aif"}
SUBTITLE_EXTENSIONS = {".srt"}
MEDIA_EXTENSIONS = VIDEO_EXTENSIONS | AUDIO_EXTENSIONS
TEMP_TREE_NAME = "字幕临时文件"


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(path)


def content_sha256(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Hash file content without loading large media into memory."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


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


def _output_path(path: Path, output_dir: Path | None) -> Path:
    target_dir = Path(output_dir) if output_dir else path.parent
    target_dir.mkdir(parents=True, exist_ok=True)
    return target_dir


def original_srt_path(
    video_path: Path,
    language: str,
    output_dir: Path | None = None,
    input_type: str | None = None,
) -> Path:
    stem = normalize_subtitle_stem(video_path.stem) if input_type == "subtitle" else video_path.stem
    return _output_path(video_path, output_dir) / f"{stem}{language_suffix(language)}.srt"


def asr_candidate_srt_path(
    media_path: Path,
    position: int,
    preset: str,
    output_dir: Path | None = None,
) -> Path:
    token = sanitize_model_token(preset)
    return _output_path(media_path, output_dir) / f"{media_path.stem}_asr-{position}_{token}.srt"


def cleaned_srt_path(subtitle_path: Path, output_dir: Path | None = None) -> Path:
    return _output_path(subtitle_path, output_dir) / f"{subtitle_path.stem}.cleaned{subtitle_path.suffix}"


def normalize_subtitle_stem(stem: str) -> str:
    return re.sub(r"(?i)(?:[_\-.](jp|ja|jpn|eng|en|ko|kor|zh|yue))$", "", stem)


def chinese_srt_path(
    source_path: Path,
    input_type: str,
    output_dir: Path | None = None,
    target_language: str = "zh",
) -> Path:
    target_dir = _output_path(source_path, output_dir)
    if input_type == "video":
        candidate = target_dir / f"{source_path.stem}.srt"
        return candidate if candidate != source_path else target_dir / f"{source_path.stem}{language_suffix(target_language)}.srt"

    stem = source_path.stem
    # 常见原文字幕命名形如 xxx_JP.srt / xxx_eng.srt，输出中文时回到视频主 stem。
    normalized = normalize_subtitle_stem(stem)
    parent = target_dir
    for ext in MEDIA_EXTENSIONS:
        candidate = parent / f"{normalized}{ext}"
        if candidate.exists():
            candidate = candidate.with_suffix(".srt")
            if candidate != source_path:
                return candidate
    target_suffix = language_suffix(target_language) if target_language.lower() not in {"zh", "cmn"} else ""
    candidate = parent / f"{normalized}{target_suffix}.srt"
    if candidate == source_path:
        candidate = parent / f"{normalized}{language_suffix(target_language)}.srt"
    return candidate


def scan_inputs(directory: Path, known_model_tokens: Iterable[str] | None = None) -> list[Path]:
    known = tuple(known_model_tokens or ())
    files: list[Path] = []
    # The dedicated temporary tree is a retained workspace, not an input
    # source. Prune it before descending so batch scans cannot re-ingest stale
    # ASR candidates, JSON documents, or published sidecars.
    for root, directories, names in os.walk(directory):
        directories[:] = [name for name in directories if name != TEMP_TREE_NAME]
        for name in names:
            path = Path(root) / name
            if path.suffix.lower() in MEDIA_EXTENSIONS:
                files.append(path)
                continue
            if path.suffix.lower() in SUBTITLE_EXTENSIONS and not _is_generated_subtitle(path, known):
                files.append(path)
    return sorted(files)


def _sidecar_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.videosubtitle.json")


def sidecar_path(path: Path) -> Path:
    return _sidecar_path(path)


def _fingerprint(path: Path) -> tuple[str, int] | None:
    try:
        data = path.read_bytes()
    except OSError:
        return None
    return hashlib.sha256(data).hexdigest(), len(data)


def _reconcile_sidecar(path: Path, sidecar: Path, payload: dict) -> bool:
    token = str(payload.get("reservation_token") or "")
    if not token or not path.exists():
        return False
    try:
        content = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return False
    if content != token:
        return False
    try:
        path.unlink(missing_ok=True)
        sidecar.unlink(missing_ok=True)
    except OSError:
        return False
    return True


def _load_sidecar(path: Path) -> tuple[dict | None, bool]:
    sidecar = _sidecar_path(path)
    if not sidecar.exists():
        return None, False
    try:
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None, False
    if not isinstance(payload, dict):
        return None, False
    if _reconcile_sidecar(path, sidecar, payload):
        return payload, True
    expected = payload.get("expected") if isinstance(payload.get("expected"), dict) else {}
    expected_hash = payload.get("expected_sha256") or payload.get("sha256") or expected.get("sha256")
    expected_size = payload.get("expected_size") if payload.get("expected_size") is not None else payload.get("size", expected.get("size"))
    actual = _fingerprint(path)
    if expected_hash and expected_size is not None and actual is not None:
        try:
            valid = actual == (str(expected_hash), int(expected_size))
        except (TypeError, ValueError):
            valid = False
        if valid:
            return payload, True
        try:
            sidecar.unlink(missing_ok=True)
        except OSError:
            pass
        return payload, False
    return payload, False


def sanitize_model_token(value: str | None) -> str:
    value = unicodedata.normalize("NFKC", str(value or "")).strip()
    value = re.sub(r"[\x00-\x1f\x7f]", "", value)
    value = re.sub(r'[<>:"/\\|?*]', "_", value)
    # Keep meaningful model hyphens, while folding whitespace/dots and runs
    # of separators to a stable Windows-safe underscore token.
    value = re.sub(r"[\s.]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("_ .")
    if not value:
        value = "model"
    if value.upper().split(".", 1)[0] in {
        "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
        "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
    }:
        value = f"model-{value}"
    return value[:64].rstrip("_ .") or "model"


normalize_model_token = sanitize_model_token


def _known_model_suffix(stem: str, known_model_tokens: Iterable[str]) -> bool:
    lowered = stem.casefold()
    tokens = {sanitize_model_token(item).casefold() for item in known_model_tokens if item}
    return any(re.search(rf"(?:[_\-.]){re.escape(token)}(?:_\d+)?$", lowered) for token in tokens)


def _is_generated_subtitle(path: Path, known_model_tokens: Iterable[str] | None = None) -> bool:
    known_model_tokens = known_model_tokens or ()
    payload, valid_sidecar = _load_sidecar(path)
    if payload is not None:
        # A parseable but mismatching sidecar means the user replaced the
        # artifact. It is deliberately treated as an input regardless of its
        # generated-looking suffix.
        return valid_sidecar
    stem = path.stem.lower()
    if stem.endswith(".cleaned"):
        return True
    if any(path.with_name(f"{path.stem}{extension}").exists() for extension in MEDIA_EXTENSIONS):
        return True
    if not re.search(r"(?i)[_\-.](?:jp|ja|jpn|eng|en|ko|kor|zh|yue)$", stem):
        source_variants = path.parent.glob(f"{path.stem}_*.srt")
        if any(re.search(r"(?i)[_\-.](?:jp|ja|jpn|eng|en|ko|kor|zh|yue)$", item.stem) for item in source_variants):
            return True
    # Target subtitles generated by the default and supported language suffixes.
    # `_jp` is deliberately not filtered: source subtitles are commonly named
    # `*_JP.srt`, while generated Japanese targets are outside the default flow.
    return stem.endswith(("_zh", "_eng", "_ko", "_yue")) or _known_model_suffix(stem, known_model_tokens)


def should_skip_video(path: Path, known_model_tokens: Iterable[str] | None = None) -> bool:
    plain = path.with_suffix(".srt")
    if plain.exists() and not _is_generated_subtitle(plain, known_model_tokens):
        return True
    pattern = f"{path.stem}_*.srt"
    return any(
        item.exists() and not _is_generated_subtitle(item, known_model_tokens)
        for item in path.parent.glob(pattern)
    )
