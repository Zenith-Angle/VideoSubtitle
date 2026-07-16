"""Create privacy-safe, reproducible audio fixtures for local ASR benchmarks."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
LABEL_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")
MANIFEST_NAME = "manifest.json"
AUDIO_SPEC = {
    "container": "wav",
    "sample_rate_hz": 16000,
    "channels": 1,
    "sample_format": "s16le",
}
DEFAULT_LABELS = ("opening", "dialogue-a", "dialogue-b", "late")


class BenchmarkError(RuntimeError):
    """An expected input, safety, or media-tool error."""


@dataclass(frozen=True)
class Clip:
    label: str
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


def parse_clip_spec(value: str) -> Clip:
    """Parse ``label:start:end`` and validate syntax independent of media duration."""

    parts = value.split(":")
    if len(parts) != 3:
        raise BenchmarkError("clip must use label:start:end")
    label, start_text, end_text = parts
    if not LABEL_RE.fullmatch(label):
        raise BenchmarkError("clip label is invalid")
    try:
        start = float(start_text)
        end = float(end_text)
    except ValueError as exc:
        raise BenchmarkError("clip times must be numbers") from exc
    if not math.isfinite(start) or not math.isfinite(end) or start < 0 or start >= end:
        raise BenchmarkError("clip interval is invalid")
    return Clip(label=label, start=start, end=end)


def validate_clips(clips: Sequence[Clip], duration: float) -> list[Clip]:
    """Validate bounds, labels, uniqueness, and non-overlap for a media duration."""

    if not math.isfinite(duration) or duration <= 0:
        raise BenchmarkError("media duration is invalid")
    normalized = list(clips)
    labels = [clip.label for clip in normalized]
    if len(labels) != len(set(labels)):
        raise BenchmarkError("clip labels must be unique")
    for clip in normalized:
        if not LABEL_RE.fullmatch(clip.label):
            raise BenchmarkError("clip label is invalid")
        if (
            not math.isfinite(clip.start)
            or not math.isfinite(clip.end)
            or clip.start < 0
            or clip.start >= clip.end
            or clip.end > duration
        ):
            raise BenchmarkError("clip interval is outside media duration")
    ordered = sorted(normalized, key=lambda item: item.start)
    if any(current.start < previous.end for previous, current in zip(ordered, ordered[1:])):
        raise BenchmarkError("clip intervals must not overlap")
    return normalized


def default_clips(duration: float) -> list[Clip]:
    """Return four neutral, deterministic short clips across the media."""

    if not math.isfinite(duration) or duration <= 0:
        raise BenchmarkError("media duration is invalid")
    clip_duration = min(30.0, duration / 10)
    anchors = (0.05, 0.35, 0.65, 0.90)
    return [
        Clip(
            label,
            min(duration - clip_duration, duration * anchor),
            min(duration, min(duration - clip_duration, duration * anchor) + clip_duration),
        )
        for label, anchor in zip(DEFAULT_LABELS, anchors)
    ]


def validate_output_dir(output_dir: Path, *, repo_root: Path = REPO_ROOT) -> Path:
    """Resolve and enforce strict containment beneath ``repo_root/cache``."""

    resolved_repo = Path(repo_root).expanduser().resolve()
    cache_root = (resolved_repo / "cache").resolve(strict=False)
    if resolved_repo not in cache_root.parents:
        raise BenchmarkError("repository cache must remain inside repository")
    candidate = Path(output_dir).expanduser().resolve(strict=False)
    if candidate == cache_root or cache_root not in candidate.parents:
        raise BenchmarkError("output directory must be a subdirectory of repository cache")
    if candidate.exists() and not candidate.is_dir():
        raise BenchmarkError("output directory is not a directory")
    try:
        candidate.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise BenchmarkError("cannot create output directory") from exc
    # Re-resolve after mkdir so a concurrently-created symlink cannot escape cache.
    resolved_after_create = candidate.resolve(strict=True)
    if resolved_after_create == cache_root or cache_root not in resolved_after_create.parents:
        raise BenchmarkError("output directory must remain inside repository cache")
    return resolved_after_create


def _run_checked(command: Sequence[str]) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            list(command),
            check=True,
            capture_output=True,
            text=True,
            shell=False,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise BenchmarkError("media tool execution failed") from exc


def probe_duration(video: Path, ffprobe: str) -> float:
    result = _run_checked(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video),
        ]
    )
    raw = result.stdout.strip().splitlines()
    if not raw:
        raise BenchmarkError("ffprobe returned no duration")
    try:
        duration = float(raw[0].strip())
    except ValueError as exc:
        raise BenchmarkError("ffprobe returned invalid duration") from exc
    if not math.isfinite(duration) or duration <= 0:
        raise BenchmarkError("media duration is invalid")
    return duration


def tool_version(tool: str) -> str:
    try:
        result = _run_checked([tool, "-version"])
    except BenchmarkError:
        return "unknown"
    for stream in (result.stdout, result.stderr):
        for line in stream.splitlines():
            line = line.strip()
            if line:
                return line
    return "unknown"


def _git_head(repo_root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            check=True,
            capture_output=True,
            text=True,
            shell=False,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    head = result.stdout.strip().splitlines()[0] if result.stdout.strip() else ""
    return head if re.fullmatch(r"[0-9a-fA-F]{7,64}", head) else None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_ffmpeg_clip(
    *, video: Path, target: Path, clip: Clip, ffmpeg: str, output_dir: Path
) -> None:
    fd, temp_name = tempfile.mkstemp(prefix=f".{clip.label}.", suffix=".tmp", dir=output_dir)
    os.close(fd)
    temp_path = Path(temp_name)
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        format(clip.start, ".17g"),
        "-i",
        str(video),
        "-t",
        format(clip.duration, ".17g"),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        "-f",
        "wav",
        str(temp_path),
    ]
    try:
        _run_checked(command)
        if not temp_path.is_file():
            raise BenchmarkError("ffmpeg did not create an audio fixture")
        os.replace(temp_path, target)
    except BenchmarkError:
        try:
            temp_path.unlink()
        except FileNotFoundError:
            pass
        raise
    except OSError as exc:
        try:
            temp_path.unlink()
        except FileNotFoundError:
            pass
        raise BenchmarkError("cannot finalize audio fixture") from exc


def _atomic_write_manifest(manifest: dict, target: Path, output_dir: Path) -> None:
    fd, temp_name = tempfile.mkstemp(prefix=".manifest.", suffix=".tmp", dir=output_dir)
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(manifest, handle, ensure_ascii=True, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, target)
    except (OSError, TypeError, ValueError) as exc:
        try:
            temp_path.unlink()
        except FileNotFoundError:
            pass
        raise BenchmarkError("cannot write benchmark manifest") from exc


def prepare_benchmark(
    video: Path,
    output_dir: Path,
    *,
    clips: Sequence[Clip] | None = None,
    ffmpeg: str = "ffmpeg",
    ffprobe: str = "ffprobe",
    force: bool = False,
    repo_root: Path = REPO_ROOT,
) -> dict:
    """Generate WAV fixtures and return the redacted manifest."""

    destination = validate_output_dir(Path(output_dir), repo_root=repo_root)
    video_path = Path(video).expanduser().resolve(strict=False)
    if not video_path.is_file():
        raise BenchmarkError("input video is unavailable")
    duration = probe_duration(video_path, ffprobe)
    chosen_clips = default_clips(duration) if clips is None else list(clips)
    chosen_clips = validate_clips(chosen_clips, duration)
    targets = [destination / MANIFEST_NAME, *(destination / f"{clip.label}.wav" for clip in chosen_clips)]
    if not force and any(path.exists() or path.is_symlink() for path in targets):
        raise BenchmarkError("benchmark output already exists; use --force to overwrite generated files")

    video_hash = _sha256(video_path)
    clip_entries: list[dict] = []
    for clip in chosen_clips:
        wav_name = f"{clip.label}.wav"
        target = destination / wav_name
        _atomic_ffmpeg_clip(
            video=video_path,
            target=target,
            clip=clip,
            ffmpeg=ffmpeg,
            output_dir=destination,
        )
        clip_entries.append(
            {
                "label": clip.label,
                "start": clip.start,
                "end": clip.end,
                "duration": clip.duration,
                "file": wav_name,
                "sha256": _sha256(target),
                "bytes": target.stat().st_size,
                "audio": dict(AUDIO_SPEC),
            }
        )

    manifest: dict = {
        "schema_version": 1,
        "video": {
            "sha256": video_hash,
            "bytes": video_path.stat().st_size,
            "duration": duration,
        },
        "clips": clip_entries,
        "tools": {"ffmpeg": tool_version(ffmpeg), "ffprobe": tool_version(ffprobe)},
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
    }
    git_head = _git_head(Path(repo_root).resolve())
    if git_head is not None:
        manifest["git_head"] = git_head
    _atomic_write_manifest(manifest, destination / MANIFEST_NAME, destination)
    return manifest


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--clip", action="append", default=None, metavar="LABEL:START:END")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--force", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        clips = None if args.clip is None else [parse_clip_spec(value) for value in args.clip]
        prepare_benchmark(
            args.video,
            args.output_dir,
            clips=clips,
            ffmpeg=args.ffmpeg,
            ffprobe=args.ffprobe,
            force=args.force,
        )
    except BenchmarkError as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
