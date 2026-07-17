"""Run a privacy-safe, local-only ASR pass over one media file.

The runner intentionally stops at raw ASR.  It does not construct a
``TaskService`` or a translation client, and it never puts a media path or
subtitle text in ``summary.json``.  Both the input and output are constrained
to the repository ``cache`` directory so an invocation cannot write to an
arbitrary location.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


SCRIPT_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPT_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_REPO_ROOT))

from scripts.prepare_asr_benchmark import BenchmarkError, _git_head, probe_duration, validate_output_dir
from video_subtitle.config.manager import ConfigManager
from video_subtitle.config.paths import AppPaths
from video_subtitle.domain.models import SubtitleSegment
from video_subtitle.infra.model_assets import ASR_PRESET_ORDER, resolve_asr_preset
from video_subtitle.services.asr_service import ASRService
from video_subtitle.services.audio_service import AudioService


REPO_ROOT = SCRIPT_REPO_ROOT
SUMMARY_NAME = "summary.json"
ORIGINAL_NAME = "original.srt"
MEDIA_AUDIO_SUFFIXES = {".aac", ".flac", ".m4a", ".mp3", ".ogg", ".opus", ".wav", ".wma"}
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class FullAsrBenchmarkError(BenchmarkError):
    """An expected input, safety, media-tool, or local-model error."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _safe_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _segment_value(segment: Any, key: str, default: Any = None) -> Any:
    if isinstance(segment, dict):
        return segment.get(key, default)
    return getattr(segment, key, default)


def _cache_root(repo_root: Path) -> Path:
    root = Path(repo_root).expanduser().resolve()
    cache = (root / "cache").resolve(strict=False)
    if root not in cache.parents:
        raise FullAsrBenchmarkError("repository cache is outside repository")
    return cache


def _resolve_cache_path(value: Path | str, *, repo_root: Path, must_exist: bool = False) -> Path:
    """Resolve a path and reject symlinks/paths escaping ``repo_root/cache``."""

    cache = _cache_root(repo_root)
    raw = Path(value).expanduser()
    candidate = raw if raw.is_absolute() else Path(repo_root).resolve() / raw
    resolved = candidate.resolve(strict=False)
    if resolved != cache and cache not in resolved.parents:
        raise FullAsrBenchmarkError("path must remain under repository cache")
    if must_exist and (not resolved.exists() or not resolved.is_file()):
        raise FullAsrBenchmarkError("input media is unavailable")
    return resolved


def _validate_input(input_path: Path | str, *, repo_root: Path) -> Path:
    path = _resolve_cache_path(input_path, repo_root=repo_root, must_exist=True)
    if path.is_symlink():
        raise FullAsrBenchmarkError("input media must not be a symlink")
    if path.stat().st_size <= 0:
        raise FullAsrBenchmarkError("input media is empty")
    return path


def _validate_destination(output_dir: Path | str, *, repo_root: Path) -> Path:
    try:
        destination = validate_output_dir(_resolve_cache_path(output_dir, repo_root=repo_root), repo_root=repo_root)
    except BenchmarkError as exc:
        raise FullAsrBenchmarkError(str(exc)) from exc
    return destination


def _source_kind(media_path: Path) -> str:
    return "audio" if media_path.suffix.lower() in MEDIA_AUDIO_SUFFIXES else "video"


def _atomic_json(path: Path, payload: dict[str, Any], output_dir: Path) -> None:
    """Write JSON in the destination and replace the target only after fsync."""

    fd, temp_name = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".tmp", dir=output_dir)
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=True, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    except (OSError, TypeError, ValueError) as exc:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise FullAsrBenchmarkError("cannot write benchmark summary") from exc


def _atomic_srt(path: Path, content: str, output_dir: Path) -> None:
    """Write subtitle text atomically without leaving a partial SRT."""

    fd, temp_name = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".tmp", dir=output_dir)
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    except OSError as exc:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise FullAsrBenchmarkError("cannot write original subtitle") from exc


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _summary_matches(summary: dict[str, Any] | None, *, input_sha256: str, preset: str) -> bool:
    if not summary:
        return False
    summary_hash = summary.get("input_sha256")
    if not summary_hash and isinstance(summary.get("input"), dict):
        summary_hash = summary["input"].get("sha256")
    summary_preset = summary.get("preset")
    if isinstance(summary_preset, dict):
        summary_preset = summary_preset.get("name")
    return summary_hash == input_sha256 and summary_preset == preset and summary.get("status") == "completed"


def _ensure_output_policy(destination: Path, *, input_sha256: str, preset: str, force: bool) -> bool:
    """Return True for a resumable hit; otherwise enforce exact-output policy."""

    original = destination / ORIGINAL_NAME
    summary_path = destination / SUMMARY_NAME
    if not force and original.is_file() and summary_path.is_file():
        if _summary_matches(_read_json(summary_path), input_sha256=input_sha256, preset=preset):
            return True
    if not force and any(path.exists() or path.is_symlink() for path in (original, summary_path)):
        raise FullAsrBenchmarkError("output already exists; use --force")
    return False


def _format_timestamp(value: float) -> str:
    millis_total = max(0, int(round(value * 1000)))
    hours, remainder = divmod(millis_total, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def _normalise_segments(raw_segments: Iterable[Any]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for raw in raw_segments:
        start = _safe_float(_segment_value(raw, "start"))
        end = _safe_float(_segment_value(raw, "end"))
        text = str(_segment_value(raw, "text", "") or "")
        if not text.strip():
            continue
        language = str(_segment_value(raw, "language", "") or "")
        result.append({"start": start, "end": end, "text": text, "language": language})
    return result


def _render_srt(segments: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for segment in segments:
        start = segment["start"] if segment["start"] is not None else 0.0
        end = segment["end"] if segment["end"] is not None else start + 0.05
        start = max(0.0, start)
        end = max(start + 0.001, end)
        text = segment["text"].replace("\r\n", "\n").replace("\r", "\n").strip("\n")
        if not text:
            continue
        index = len(blocks) + 1
        blocks.append(f"{index}\n{_format_timestamp(start)} --> {_format_timestamp(end)}\n{text}\n")
    return "\n".join(blocks) + ("\n" if blocks else "")


def _metrics(segments: list[dict[str, Any]], duration: float | None) -> dict[str, Any]:
    invalid = 0
    overlaps = 0
    valid_intervals: list[tuple[float, float]] = []
    previous: tuple[float, float] | None = None
    compact_texts: list[str] = []
    char_count = 0
    for segment in segments:
        start, end = segment["start"], segment["end"]
        text = segment["text"]
        char_count += sum(1 for char in text if not char.isspace())
        compact_texts.append(re.sub(r"\s+", "", text).casefold())
        valid = (
            start is not None
            and end is not None
            and start >= 0
            and end > start
            and (duration is None or end <= duration)
        )
        if not valid:
            invalid += 1
            continue
        interval = (start, end)
        if previous and start < previous[1]:
            overlaps += 1
        previous = interval
        valid_intervals.append(interval)

    repeated = sum(bool(text and text == previous_text) for previous_text, text in zip(compact_texts, compact_texts[1:]))
    merged_intervals: list[tuple[float, float]] = []
    for start, end in sorted(valid_intervals):
        if merged_intervals and start <= merged_intervals[-1][1]:
            previous_start, previous_end = merged_intervals[-1]
            merged_intervals[-1] = (previous_start, max(previous_end, end))
        else:
            merged_intervals.append((start, end))
    union_length = sum(end - start for start, end in merged_intervals)
    coverage = None
    if duration is not None and duration > 0:
        coverage = round(max(0.0, min(1.0, union_length / duration)), 6)
    return {
        "cue_count": len(segments),
        "char_count": char_count,
        "overlaps": overlaps,
        "invalid_timestamps": invalid,
        "repetition": {"adjacent_duplicate_cues": repeated, "adjacent_duplicate_ratio": round(repeated / max(1, len(segments) - 1), 6)},
        "coverage_proxy": coverage,
    }


def _resource_snapshot() -> dict[str, Any]:
    resource: dict[str, Any] = {"device": "unknown", "cuda_available": None}
    torch = sys.modules.get("torch")
    if torch is None:
        return resource
    try:
        available = bool(torch.cuda.is_available())
    except Exception:
        available = None
    resource["cuda_available"] = available
    resource["device"] = "cuda:0" if available else "cpu"
    return resource


def _stage_call(method: Any, media_path: Path) -> Path:
    try:
        parameters = inspect.signature(method).parameters
    except (TypeError, ValueError):
        parameters = {}
    kwargs = {"progress_callback": None} if "progress_callback" in parameters else {}
    return Path(method(media_path, **kwargs))


def _probe_duration_safe(media_path: Path, ffprobe_path: str) -> float | None:
    try:
        return probe_duration(media_path, ffprobe_path)
    except Exception:
        return None


def _base_summary(*, input_sha256: str, input_bytes: int, preset: str, language: str, repo_root: Path) -> dict[str, Any]:
    spec = resolve_asr_preset(preset)
    summary: dict[str, Any] = {
        "schema": 1,
        "status": "completed",
        "generated_at": _utc_now(),
        "input_sha256": input_sha256,
        "input_bytes": input_bytes,
        "input": {"sha256": input_sha256, "bytes": input_bytes},
        "preset": preset,
        "provider": spec.provider,
        "model": spec.model_name,
        "language": language,
        "translation_enabled": False,
        "llm_fallback": False,
        "errors_by_class": {},
    }
    head = _git_head(Path(repo_root))
    if head:
        summary["git_head"] = head
    return summary


def run_benchmark(
    input_path: Path | str,
    output_dir: Path | str,
    *,
    preset: str,
    language: str = "ja",
    force: bool = False,
    repo_root: Path = REPO_ROOT,
    config_path: Path | str | None = None,
    audio_service: AudioService | None = None,
    asr_service: ASRService | None = None,
) -> int:
    """Run local ASR and return ``0`` on completion/resume, ``1`` on failure."""

    errors: Counter[str] = Counter()
    input_file: Path | None = None
    destination: Path | None = None
    summary: dict[str, Any] | None = None
    audio_path: Path | None = None
    started = time.monotonic()
    stages: dict[str, float] = {}
    owns_audio_path = audio_service is None
    try:
        if preset not in ASR_PRESET_ORDER:
            raise FullAsrBenchmarkError("unknown ASR preset")
        input_file = _validate_input(input_path, repo_root=repo_root)
        destination = _validate_destination(output_dir, repo_root=repo_root)
        input_hash = _sha256(input_file)
        if _ensure_output_policy(destination, input_sha256=input_hash, preset=preset, force=force):
            return 0
        summary = _base_summary(
            input_sha256=input_hash,
            input_bytes=input_file.stat().st_size,
            preset=preset,
            language=language,
            repo_root=repo_root,
        )
        config_file = Path(config_path).expanduser() if config_path else Path(repo_root).resolve() / "config.json"
        if not config_file.is_absolute():
            config_file = Path(repo_root).resolve() / config_file
        config = ConfigManager(AppPaths(Path(repo_root).resolve(), config_file))
        audio_service = audio_service or AudioService(config)
        asr_service = asr_service or ASRService(config)

        duration = _probe_duration_safe(input_file, config.ffprobe_path())
        extract_started = time.monotonic()
        method = audio_service.prepare_audio if _source_kind(input_file) == "audio" else audio_service.extract_audio
        audio_path = _stage_call(method, input_file)
        stages["extract_audio_seconds"] = round(time.monotonic() - extract_started, 6)
        if duration is None:
            duration = _probe_duration_safe(audio_path, config.ffprobe_path())

        asr_started = time.monotonic()
        raw_segments = asr_service.transcribe(
            audio_path,
            progress_callback=None,
            asr_config_override={"preset": preset, "language": language},
        )
        stages["asr_seconds"] = round(time.monotonic() - asr_started, 6)
        segments = _normalise_segments(raw_segments)
        if duration is None:
            max_end = max((segment["end"] or 0.0 for segment in segments), default=0.0)
            duration = max_end if max_end > 0 else None
            if duration is None:
                errors["DurationProbeError"] += 1

        summary["duration_seconds"] = duration
        summary["input"]["duration_seconds"] = duration
        summary["metrics"] = _metrics(segments, duration)
        summary.update({key: value for key, value in summary["metrics"].items() if key in {"cue_count", "char_count"}})
        srt = _render_srt(segments)
        write_started = time.monotonic()
        _atomic_srt(destination / ORIGINAL_NAME, srt, destination)
        stages["write_seconds"] = round(time.monotonic() - write_started, 6)
        output_path = destination / ORIGINAL_NAME
        summary["original_srt"] = {"sha256": _sha256(output_path), "bytes": output_path.stat().st_size}
        summary["runtime"] = {
            "total_seconds": round(time.monotonic() - started, 6),
            "stages": stages,
        }
        summary["resource"] = _resource_snapshot()
        summary["errors_by_class"] = dict(errors)
        _atomic_json(destination / SUMMARY_NAME, summary, destination)
        return 0
    except Exception as exc:
        errors[type(exc).__name__] += 1
        if destination is not None and input_file is not None:
            try:
                failed = summary or _base_summary(
                    input_sha256=_sha256(input_file),
                    input_bytes=input_file.stat().st_size,
                    preset=preset,
                    language=language,
                    repo_root=repo_root,
                )
                failed["status"] = "failed"
                failed["runtime"] = {"total_seconds": round(time.monotonic() - started, 6), "stages": stages}
                failed["resource"] = _resource_snapshot()
                failed["errors_by_class"] = dict(errors)
                _atomic_json(destination / SUMMARY_NAME, failed, destination)
            except Exception:
                pass
        return 1
    finally:
        if owns_audio_path and audio_path is not None and input_file is not None:
            try:
                if audio_path.resolve(strict=False) != input_file.resolve(strict=False):
                    audio_path.unlink(missing_ok=True)
            except OSError:
                pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a local-only full-media ASR benchmark.")
    parser.add_argument("--input", type=Path, required=True, help="media file under repository/cache")
    parser.add_argument("--output-dir", type=Path, required=True, help="output directory under repository/cache")
    parser.add_argument("--preset", choices=ASR_PRESET_ORDER, required=True)
    parser.add_argument("--language", default="ja")
    parser.add_argument("--force", action="store_true", help="replace exact existing outputs")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return run_benchmark(args.input, args.output_dir, preset=args.preset, language=args.language, force=args.force)


if __name__ == "__main__":
    raise SystemExit(main())
