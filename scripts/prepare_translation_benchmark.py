"""Prepare a redacted Japanese subtitle fixture for local translation benchmarks."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

SCRIPT_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPT_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_REPO_ROOT))

from scripts.prepare_asr_benchmark import (
    AUDIO_SPEC,
    BenchmarkError,
    REPO_ROOT,
    _git_head,
    validate_output_dir,
)


MANIFEST_NAME = "manifest.json"
SOURCE_NAME = "source.srt"
SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
LABEL_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")
TIMESTAMP_RE = re.compile(
    r"^(?P<hours>\d{2,}):(?P<minutes>\d{2}):(?P<seconds>\d{2}),(?P<millis>\d{3})$"
)
TIMING_RE = re.compile(
    r"^(?P<start>\d{2,}:\d{2}:\d{2},\d{3})\s+-->\s+"
    r"(?P<end>\d{2,}:\d{2}:\d{2},\d{3})$"
)


@dataclass(frozen=True)
class Cue:
    """A strictly parsed SRT cue; timestamps retain their source spelling."""

    index: int
    start_ms: int
    end_ms: int
    start_timestamp: str
    end_timestamp: str
    text: str

    @property
    def start(self) -> float:
        return self.start_ms / 1000.0

    @property
    def end(self) -> float:
        return self.end_ms / 1000.0


@dataclass(frozen=True)
class FixtureWindow:
    label: str
    start: float
    end: float


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _validate_sha(value: Any, name: str) -> str:
    if not isinstance(value, str) or not SHA256_RE.fullmatch(value):
        raise BenchmarkError(f"invalid audio fixture {name}")
    return value.lower()


def _parse_timestamp(value: str) -> int:
    match = TIMESTAMP_RE.fullmatch(value)
    if match is None:
        raise BenchmarkError("SRT timestamp is invalid")
    hours = int(match.group("hours"))
    minutes = int(match.group("minutes"))
    seconds = int(match.group("seconds"))
    millis = int(match.group("millis"))
    if minutes >= 60 or seconds >= 60:
        raise BenchmarkError("SRT timestamp is invalid")
    return ((hours * 60 + minutes) * 60 + seconds) * 1000 + millis


def parse_srt_text(content: str) -> list[Cue]:
    """Parse all SRT blocks and reject every malformed or unparsed block."""

    normalized = content.replace("\r\n", "\n").replace("\r", "\n")
    if not normalized.strip():
        raise BenchmarkError("SRT is empty")
    blocks = re.split(r"\n[ \t]*\n", normalized.strip("\n"))
    cues: list[Cue] = []
    expected_index = 1
    for block_number, block in enumerate(blocks, 1):
        lines = block.split("\n")
        if len(lines) < 3:
            raise BenchmarkError(f"SRT block {block_number} is malformed")
        index_line = lines[0].strip()
        if not re.fullmatch(r"[0-9]+", index_line):
            raise BenchmarkError(f"SRT block {block_number} has an invalid cue id")
        index = int(index_line)
        if index != expected_index:
            raise BenchmarkError("SRT cue ids must be unique and sequential from 1")
        timing = TIMING_RE.fullmatch(lines[1].strip())
        if timing is None:
            raise BenchmarkError(f"SRT block {block_number} has an invalid timing line")
        start_timestamp = timing.group("start")
        end_timestamp = timing.group("end")
        start_ms = _parse_timestamp(start_timestamp)
        end_ms = _parse_timestamp(end_timestamp)
        if start_ms >= end_ms:
            raise BenchmarkError(f"SRT block {block_number} has a non-positive interval")
        text_lines = lines[2:]
        if not text_lines or not any(line.strip() for line in text_lines):
            raise BenchmarkError(f"SRT block {block_number} has empty text")
        for position, line in enumerate(text_lines[:-1]):
            if re.fullmatch(r"[0-9]+", line.strip()) and TIMING_RE.fullmatch(text_lines[position + 1].strip()):
                raise BenchmarkError("SRT is missing a blank block separator")
        text = "\n".join(text_lines)
        cues.append(Cue(index, start_ms, end_ms, start_timestamp, end_timestamp, text))
        expected_index += 1
    return cues


def parse_srt(path: Path) -> tuple[list[Cue], bytes]:
    """Read UTF-8 SRT bytes, returning parsed cues and bytes for source hashing."""

    source = Path(path).expanduser()
    try:
        raw = source.read_bytes()
    except (OSError, ValueError) as exc:
        raise BenchmarkError("source SRT is unavailable") from exc
    try:
        content = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise BenchmarkError("source SRT must be valid UTF-8") from exc
    return parse_srt_text(content), raw


def _cue_record(cue: Cue) -> str:
    return f"{cue.start_timestamp} --> {cue.end_timestamp}\n{cue.text}"


def _cue_hash(cues: Sequence[Cue]) -> str:
    # The canonical record includes timestamps and text but no source cue id.
    payload = "\n\n".join(_cue_record(cue) for cue in cues)
    return _sha256_bytes(payload.encode("utf-8"))


def _cue_overlaps(cue: Cue, window: FixtureWindow) -> bool:
    return cue.start < window.end and cue.end > window.start


def _resolve_existing_fixture_dir(path: Path, *, repo_root: Path) -> Path:
    root = Path(repo_root).expanduser().resolve()
    cache_root = (root / "cache").resolve(strict=False)
    if root not in cache_root.parents:
        raise BenchmarkError("repository cache must remain inside repository")
    candidate = Path(path).expanduser().resolve(strict=False)
    if candidate == cache_root or cache_root not in candidate.parents:
        raise BenchmarkError("audio fixture directory must be beneath repository cache")
    if not candidate.is_dir():
        raise BenchmarkError("audio fixture directory is unavailable")
    resolved = candidate.resolve(strict=True)
    if resolved == cache_root or cache_root not in resolved.parents:
        raise BenchmarkError("audio fixture directory must remain inside repository cache")
    return resolved


def _validate_audio_fixture(path: Path, *, repo_root: Path = REPO_ROOT) -> tuple[Path, str, list[FixtureWindow]]:
    """Validate the ASR fixture manifest and return windows without private paths."""

    root = _resolve_existing_fixture_dir(path, repo_root=repo_root)
    manifest_path = root / MANIFEST_NAME
    manifest_resolved = manifest_path.resolve(strict=False)
    if manifest_resolved == root or root not in manifest_resolved.parents or not manifest_path.is_file():
        raise BenchmarkError("audio fixture manifest is missing")
    manifest_hash = _sha256(manifest_path)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise BenchmarkError("audio fixture manifest is invalid") from exc
    if not isinstance(manifest, dict):
        raise BenchmarkError("audio fixture manifest is invalid")
    if manifest.get("schema_version") != 1:
        raise BenchmarkError("audio fixture manifest schema is unsupported")
    video = manifest.get("video")
    if not isinstance(video, dict):
        raise BenchmarkError("audio fixture video metadata is invalid")
    _validate_sha(video.get("sha256"), "video hash")
    video_bytes = video.get("bytes")
    if not isinstance(video_bytes, int) or isinstance(video_bytes, bool) or video_bytes < 0:
        raise BenchmarkError("audio fixture video byte size is invalid")
    if not _is_number(video.get("duration")) or float(video["duration"]) <= 0:
        raise BenchmarkError("audio fixture video duration is invalid")
    tools = manifest.get("tools")
    if (
        not isinstance(tools, dict)
        or not isinstance(tools.get("ffmpeg"), str)
        or not tools["ffmpeg"]
        or not isinstance(tools.get("ffprobe"), str)
        or not tools["ffprobe"]
        or not isinstance(manifest.get("generated_at"), str)
    ):
        raise BenchmarkError("audio fixture metadata is invalid")
    clips = manifest.get("clips")
    if not isinstance(clips, list) or not clips:
        raise BenchmarkError("audio fixture clips are missing")
    windows: list[FixtureWindow] = []
    labels: set[str] = set()
    for item in clips:
        if not isinstance(item, dict):
            raise BenchmarkError("audio fixture clip is invalid")
        label = item.get("label")
        if not isinstance(label, str) or LABEL_RE.fullmatch(label) is None or label in labels:
            raise BenchmarkError("audio fixture clip label is invalid")
        labels.add(label)
        start, end, duration = item.get("start"), item.get("end"), item.get("duration")
        if not all(_is_number(value) for value in (start, end, duration)):
            raise BenchmarkError("audio fixture clip timing is invalid")
        start, end, duration = float(start), float(end), float(duration)
        if start < 0 or start >= end or end > float(video["duration"]):
            raise BenchmarkError("audio fixture clip interval is invalid")
        if duration != end - start:
            raise BenchmarkError("audio fixture clip duration is invalid")
        filename = item.get("file")
        if (
            not isinstance(filename, str)
            or not filename
            or Path(filename).name != filename
            or "/" in filename
            or "\\" in filename
            or Path(filename).suffix.lower() != ".wav"
        ):
            raise BenchmarkError("audio fixture clip file is invalid")
        clip_path = (root / filename).resolve(strict=False)
        if clip_path == root or root not in clip_path.parents or not clip_path.is_file():
            raise BenchmarkError("audio fixture clip file is outside fixture directory")
        expected_bytes = item.get("bytes")
        if not isinstance(expected_bytes, int) or isinstance(expected_bytes, bool) or expected_bytes < 0:
            raise BenchmarkError("audio fixture clip byte size is invalid")
        expected_hash = _validate_sha(item.get("sha256"), "clip hash")
        if clip_path.stat().st_size != expected_bytes or _sha256(clip_path) != expected_hash:
            raise BenchmarkError("audio fixture clip hash does not match manifest")
        if item.get("audio") != AUDIO_SPEC:
            raise BenchmarkError("audio fixture audio specification is unsupported")
        windows.append(FixtureWindow(label, start, end))
    ordered = sorted(windows, key=lambda window: window.start)
    if any(current.start < previous.end for previous, current in zip(ordered, ordered[1:])):
        raise BenchmarkError("audio fixture clip intervals must not overlap")
    return root, manifest_hash, windows


def validate_audio_fixture(path: Path, *, repo_root: Path = REPO_ROOT) -> tuple[Path, str, list[FixtureWindow]]:
    """Public wrapper used by tests and callers that need fixture validation."""

    return _validate_audio_fixture(path, repo_root=repo_root)


def _render_srt(cues: Sequence[Cue]) -> str:
    return "".join(
        f"{number}\n{cue.start_timestamp} --> {cue.end_timestamp}\n{cue.text}\n\n"
        for number, cue in enumerate(cues, 1)
    )


def _atomic_write_text(target: Path, content: str, output_dir: Path) -> None:
    fd, temp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=output_dir)
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, target)
    except OSError as exc:
        try:
            temp_path.unlink()
        except FileNotFoundError:
            pass
        raise BenchmarkError("cannot write translation benchmark output") from exc


def prepare_translation_benchmark(
    source_srt: Path,
    audio_fixture_dir: Path,
    output_dir: Path,
    *,
    force: bool = False,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Prepare selected Japanese cues and a redacted manifest."""

    destination = validate_output_dir(Path(output_dir), repo_root=repo_root)
    targets = [destination / SOURCE_NAME, destination / MANIFEST_NAME]
    if not force and any(path.exists() or path.is_symlink() for path in targets):
        raise BenchmarkError("translation benchmark output already exists; use --force to overwrite")
    cues, source_bytes = parse_srt(Path(source_srt))
    _, fixture_hash, windows = _validate_audio_fixture(Path(audio_fixture_dir), repo_root=repo_root)
    per_window: list[dict[str, Any]] = []
    selected_by_index: dict[int, Cue] = {}
    for window in windows:
        selected = [cue for cue in cues if _cue_overlaps(cue, window)]
        for cue in selected:
            selected_by_index[cue.index] = cue
        per_window.append(
            {
                "label": window.label,
                "start": window.start,
                "end": window.end,
                "selected_cue_count": len(selected),
                "selected_cue_sha256": _cue_hash(selected),
            }
        )
    combined = [selected_by_index[index] for index in sorted(selected_by_index)]
    source_content = _render_srt(combined)
    manifest: dict[str, Any] = {
        "schema": 1,
        "schema_version": 1,
        "source": {"sha256": _sha256_bytes(source_bytes), "bytes": len(source_bytes)},
        "audio_fixture_manifest_sha256": fixture_hash,
        "windows": per_window,
        "combined": {"cue_count": len(combined), "cue_sha256": _cue_hash(combined)},
        "generated_at": _utc_now(),
    }
    git_head = _git_head(Path(repo_root).resolve())
    if git_head is not None:
        manifest["git_head"] = git_head
    _atomic_write_text(destination / SOURCE_NAME, source_content, destination)
    _atomic_write_text(
        destination / MANIFEST_NAME,
        json.dumps(manifest, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
        destination,
    )
    return manifest


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-srt", type=Path, required=True)
    parser.add_argument("--audio-fixture-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        prepare_translation_benchmark(
            args.source_srt,
            args.audio_fixture_dir,
            args.output_dir,
            force=args.force,
        )
    except BenchmarkError as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
