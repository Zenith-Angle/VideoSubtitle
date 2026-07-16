"""Run one local ASR candidate against a prepared, redacted audio fixture."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol, Sequence


SCRIPT_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPT_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_REPO_ROOT))

from scripts.prepare_asr_benchmark import (
    AUDIO_SPEC,
    BenchmarkError,
    Clip,
    REPO_ROOT,
    _git_head,
    validate_clips,
    validate_output_dir,
)


MANIFEST_NAME = "manifest.json"
TRANSCRIPTS_NAME = "transcripts.json"
SUMMARY_NAME = "summary.json"
SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
TOP_LEVEL_KEYS = {"schema_version", "video", "clips", "tools", "generated_at", "git_head"}
VIDEO_KEYS = {"sha256", "bytes", "duration"}
TOOL_KEYS = {"ffmpeg", "ffprobe"}
CLIP_KEYS = {"label", "start", "end", "duration", "file", "sha256", "bytes", "audio"}


@dataclass(frozen=True)
class FixtureClip:
    label: str
    start: float
    end: float
    duration: float
    path: Path
    audio_sha256: str
    audio_bytes: int


@dataclass(frozen=True)
class Fixture:
    root: Path
    manifest_path: Path
    manifest_sha256: str
    clips: tuple[FixtureClip, ...]


@dataclass(frozen=True)
class TranscriptSegment:
    start: float
    end: float
    text: str
    language: str
    timestamp_valid: bool = True


class CandidateAdapter(Protocol):
    def load(self) -> None:
        """Load model weights exactly once."""

    def transcribe(self, audio_path: Path, duration: float) -> list[TranscriptSegment]:
        """Transcribe one fixture clip without exposing paths in the result."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _require_keys(value: Any, required: set[str], allowed: set[str], name: str) -> dict[str, Any]:
    if not isinstance(value, dict) or not set(value).issubset(allowed) or not required.issubset(value):
        raise BenchmarkError(f"invalid fixture {name}")
    return value


def _validate_sha(value: Any, name: str) -> str:
    if not isinstance(value, str) or not SHA256_RE.fullmatch(value):
        raise BenchmarkError(f"invalid fixture {name}")
    return value.lower()


def _validate_fixture(fixture_dir: Path, *, repo_root: Path = REPO_ROOT) -> Fixture:
    root = validate_output_dir(fixture_dir, repo_root=repo_root)
    manifest_path = root / MANIFEST_NAME
    if not manifest_path.is_file():
        raise BenchmarkError("fixture manifest is missing")
    manifest_sha256 = _sha256(manifest_path)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise BenchmarkError("fixture manifest is invalid") from exc

    top = _require_keys(
        manifest,
        {"schema_version", "video", "clips", "tools", "generated_at"},
        TOP_LEVEL_KEYS,
        "manifest",
    )
    if top["schema_version"] != 1 or not isinstance(top["generated_at"], str):
        raise BenchmarkError("fixture manifest schema is unsupported")
    video = _require_keys(top["video"], VIDEO_KEYS, VIDEO_KEYS, "video")
    _validate_sha(video["sha256"], "video hash")
    if not isinstance(video["bytes"], int) or isinstance(video["bytes"], bool) or video["bytes"] < 0:
        raise BenchmarkError("invalid fixture video bytes")
    if not _is_number(video["duration"]) or float(video["duration"]) <= 0:
        raise BenchmarkError("invalid fixture video duration")
    tools = _require_keys(top["tools"], TOOL_KEYS, TOOL_KEYS, "tools")
    if not all(isinstance(tools[key], str) and tools[key] for key in TOOL_KEYS):
        raise BenchmarkError("invalid fixture tool versions")
    if not isinstance(top["clips"], list) or not top["clips"]:
        raise BenchmarkError("fixture clips are missing")

    clip_values: list[Clip] = []
    fixture_clips: list[FixtureClip] = []
    for item in top["clips"]:
        clip = _require_keys(item, CLIP_KEYS, CLIP_KEYS, "clip")
        if not isinstance(clip["label"], str):
            raise BenchmarkError("invalid fixture clip label")
        fields = (clip["start"], clip["end"], clip["duration"])
        if not all(_is_number(field) for field in fields):
            raise BenchmarkError("invalid fixture clip timing")
        start, end, clip_duration = (float(field) for field in fields)
        if clip_duration != end - start:
            raise BenchmarkError("invalid fixture clip duration")
        filename = clip["file"]
        if (
            not isinstance(filename, str)
            or not filename
            or Path(filename).name != filename
            or "/" in filename
            or "\\" in filename
            or Path(filename).suffix.lower() != ".wav"
        ):
            raise BenchmarkError("fixture clip file must be a wav basename")
        audio_hash = _validate_sha(clip["sha256"], "clip hash")
        if not isinstance(clip["bytes"], int) or isinstance(clip["bytes"], bool) or clip["bytes"] < 0:
            raise BenchmarkError("invalid fixture clip bytes")
        if clip["audio"] != AUDIO_SPEC:
            raise BenchmarkError("unsupported fixture audio specification")
        path = (root / filename).resolve(strict=False)
        if path == root or root not in path.parents or not path.is_file():
            raise BenchmarkError("fixture clip file is outside fixture directory")
        if path.stat().st_size != clip["bytes"] or _sha256(path) != audio_hash:
            raise BenchmarkError("fixture clip hash does not match manifest")
        clip_values.append(Clip(clip["label"], start, end))
        fixture_clips.append(FixtureClip(clip["label"], start, end, clip_duration, path, audio_hash, clip["bytes"]))

    validate_clips(clip_values, float(video["duration"]))
    return Fixture(root, manifest_path, manifest_sha256, tuple(fixture_clips))


def _language_name(language: str) -> str:
    return "Japanese" if language == "ja" else language


def _segment_value(item: Any, key: str, default: Any = None) -> Any:
    if isinstance(item, dict):
        return item.get(key, default)
    return getattr(item, key, default)


class SenseVoiceAdapter:
    def __init__(self, model_dir: Path, language: str) -> None:
        from video_subtitle.infra.asr_providers import SenseVoiceProvider
        from video_subtitle.infra.models import AsrOptions

        self.provider = SenseVoiceProvider(model_dir)
        self.options = AsrOptions(model_name="sensevoice", language=language)
        self.language = language
        self._loaded = False

    def load(self) -> None:
        if self._loaded:
            return
        loader = getattr(self.provider, "_load_model", None)
        if callable(loader):
            loader()
        self._loaded = True

    def transcribe(self, audio_path: Path, duration: float) -> list[TranscriptSegment]:
        transcript = self.provider.transcribe(audio_path, self.options)
        language = str(getattr(transcript, "language", None) or self.language)
        result: list[TranscriptSegment] = []
        for item in getattr(transcript, "segments", []) or []:
            start, start_valid = _safe_float(_segment_value(item, "start"), 0.0)
            end, end_valid = _safe_float(_segment_value(item, "end"), 0.0)
            valid = start_valid and end_valid and _valid_timestamp(start, end, duration)
            result.append(
                TranscriptSegment(
                    start=start,
                    end=end,
                    text=str(_segment_value(item, "text", "") or ""),
                    language=language,
                    timestamp_valid=valid,
                )
            )
        return result


class Qwen3Adapter:
    def __init__(self, model_path: Path, language: str) -> None:
        self.model_path = model_path
        self.language = language
        self.model: Any | None = None

    def load(self) -> None:
        if self.model is not None:
            return
        import torch
        from qwen_asr import Qwen3ASRModel

        self.model = Qwen3ASRModel.from_pretrained(
            str(self.model_path),
            dtype=torch.bfloat16,
            device_map="cuda:0",
            max_inference_batch_size=1,
            max_new_tokens=512,
        )

    def transcribe(self, audio_path: Path, duration: float) -> list[TranscriptSegment]:
        if self.model is None:
            raise BenchmarkError("candidate model is not loaded")
        raw = self.model.transcribe(audio=str(audio_path), language=_language_name(self.language))
        item = raw[0] if isinstance(raw, (list, tuple)) and raw else raw
        text = _segment_value(item, "text", "")
        if text is None and isinstance(item, str):
            text = item
        language = str(_segment_value(item, "language", None) or self.language)
        return [TranscriptSegment(0.0, duration, str(text or ""), language, True)]


class FunASRNanoAdapter:
    def __init__(self, model_path: Path, language: str) -> None:
        self.model_path = model_path
        self.language = language
        self.model: Any | None = None

    def load(self) -> None:
        if self.model is not None:
            return
        from funasr import AutoModel

        self.model = AutoModel(
            model=str(self.model_path),
            trust_remote_code=True,
            device="cuda:0",
            disable_update=True,
        )

    def transcribe(self, audio_path: Path, duration: float) -> list[TranscriptSegment]:
        if self.model is None:
            raise BenchmarkError("candidate model is not loaded")
        raw = self.model.generate(
            input=[str(audio_path)],
            cache={},
            batch_size=1,
            language="日文" if self.language == "ja" else self.language,
            itn=True,
        )
        item = raw[0] if isinstance(raw, (list, tuple)) and raw else raw
        text = str(_segment_value(item, "text", "") or "")
        timestamps = _segment_value(item, "timestamps", []) or []
        segments = _split_timestamp_tokens(timestamps, duration, self.language)
        if segments:
            timestamp_text = "".join(segment.text for segment in segments)
            if _compact_transcript_text(timestamp_text) != _compact_transcript_text(text):
                return [TranscriptSegment(0.0, duration, text, self.language, False)] if text else []
            return segments
        return [TranscriptSegment(0.0, duration, text, self.language, True)] if text else []


def _compact_transcript_text(value: str) -> str:
    return re.sub(r"\s+", "", value)


def _split_timestamp_tokens(timestamps: Sequence[Any], duration: float, language: str) -> list[TranscriptSegment]:
    segments: list[TranscriptSegment] = []
    tokens: list[str] = []
    start: float | None = None
    end: float | None = None

    def flush() -> None:
        nonlocal tokens, start, end
        text = "".join(tokens).strip()
        if text and start is not None and end is not None:
            clipped_start = min(duration, max(0.0, start))
            clipped_end = min(duration, max(clipped_start, end))
            segments.append(
                TranscriptSegment(
                    clipped_start,
                    clipped_end,
                    text,
                    language,
                    _valid_timestamp(clipped_start, clipped_end, duration),
                )
            )
        tokens, start, end = [], None, None

    for item in timestamps:
        token = str(_segment_value(item, "token", "") or "")
        token_start, start_valid = _safe_float(_segment_value(item, "start_time"), 0.0)
        token_end, end_valid = _safe_float(_segment_value(item, "end_time"), token_start)
        if not token or not start_valid or not end_valid:
            continue
        if tokens and start is not None and end is not None and token_start - end >= 0.8:
            flush()
        if start is None:
            start = token_start
        end = token_end
        tokens.append(token)
        if re.search(r"[。！？!?]$", token) or len("".join(tokens)) >= 40:
            flush()
    flush()
    return segments


def build_adapter(candidate: str, model_path: Path, language: str, model_dir: Path) -> CandidateAdapter:
    if candidate == "sensevoice":
        return SenseVoiceAdapter(model_dir, language)
    if candidate == "qwen3":
        return Qwen3Adapter(model_path, language)
    if candidate == "funasr_nano":
        return FunASRNanoAdapter(model_path, language)
    raise BenchmarkError("unsupported candidate")


def _safe_float(value: Any, fallback: float) -> tuple[float, bool]:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return fallback, False
    return (result, True) if math.isfinite(result) else (fallback, False)


def _valid_timestamp(start: float, end: float, duration: float) -> bool:
    return math.isfinite(start) and math.isfinite(end) and 0 <= start <= end <= duration


def _timestamp_checks(segments: Sequence[TranscriptSegment], duration: float) -> dict[str, bool]:
    valid = all(segment.timestamp_valid and _valid_timestamp(segment.start, segment.end, duration) for segment in segments)
    monotonic = all(
        previous.start <= current.start and previous.end <= current.end
        for previous, current in zip(segments, segments[1:])
    )
    within_clip = all(0 <= segment.start <= segment.end <= duration for segment in segments)
    return {"valid": valid, "monotonic": monotonic, "within_clip": within_clip}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _atomic_json(path: Path, payload: dict[str, Any], output_dir: Path) -> None:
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
            temp_path.unlink()
        except FileNotFoundError:
            pass
        raise BenchmarkError("cannot write benchmark output") from exc


def _resource_snapshot(torch_module: Any | None, cuda_available: bool) -> dict[str, Any]:
    resource: dict[str, Any] = {"cuda_available": cuda_available, "device": "cuda:0" if cuda_available else "cpu"}
    if torch_module is not None and cuda_available:
        try:
            resource["max_memory_allocated_bytes"] = int(torch_module.cuda.max_memory_allocated(0))
            resource["max_memory_reserved_bytes"] = int(torch_module.cuda.max_memory_reserved(0))
        except Exception:
            resource["max_memory_allocated_bytes"] = None
            resource["max_memory_reserved_bytes"] = None
    return resource


def _prepare_resource_metrics() -> tuple[Any | None, bool]:
    try:
        import torch
    except Exception:
        return None, False
    available = bool(torch.cuda.is_available())
    if available:
        try:
            torch.cuda.reset_peak_memory_stats(0)
        except Exception:
            pass
    return torch, available


def _base_summary(
    *, candidate: str, model_revision: str, model_path_hash: str, fixture_hash: str | None, repo_root: Path
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "schema": 1,
        "candidate": candidate,
        "model_revision": model_revision,
        "model_path_hash": model_path_hash,
        "fixture_manifest_sha256": fixture_hash,
        "generated_at": _utc_now(),
    }
    head = _git_head(repo_root)
    if head is not None:
        summary["git_head"] = head
    return summary


def run_benchmark(
    fixture_dir: Path,
    output_dir: Path,
    *,
    candidate: str,
    model_path: Path,
    model_revision: str,
    language: str = "ja",
    force: bool = False,
    model_dir: Path | None = None,
    repo_root: Path = REPO_ROOT,
) -> int:
    destination: Path | None = None
    fixture_hash: str | None = None
    model_hash = _sha256_text(str(Path(model_path).expanduser().resolve(strict=False)))
    try:
        destination = validate_output_dir(output_dir, repo_root=repo_root)
    except Exception:
        return 1
    targets = [destination / TRANSCRIPTS_NAME, destination / SUMMARY_NAME]
    if not force and any(path.exists() or path.is_symlink() for path in targets):
        return 1
    try:
        fixture = _validate_fixture(fixture_dir, repo_root=repo_root)
        fixture_hash = fixture.manifest_sha256
        if candidate == "qwen3" and model_dir is not None:
            raise BenchmarkError("model-dir is only valid for sensevoice")
        adapter = build_adapter(candidate, Path(model_path).expanduser().resolve(strict=False), language, model_dir or (Path(repo_root) / "models"))
        process_started = time.monotonic()
        torch_module, cuda_available = _prepare_resource_metrics()
        load_started = time.monotonic()
        adapter.load()
        load_elapsed = time.monotonic() - load_started
        transcripts: list[dict[str, Any]] = []
        clip_summaries: list[dict[str, Any]] = []
        for clip in fixture.clips:
            clip_started = time.monotonic()
            segments = adapter.transcribe(clip.path, clip.duration)
            clip_elapsed = time.monotonic() - clip_started
            transcript_segments = [
                {"start": segment.start, "end": segment.end, "text": segment.text, "language": segment.language}
                for segment in segments
            ]
            transcripts.append({"label": clip.label, "segments": transcript_segments})
            combined_text = "\n".join(segment.text for segment in segments)
            clip_summaries.append(
                {
                    "label": clip.label,
                    "audio_sha256": clip.audio_sha256,
                    "elapsed": clip_elapsed,
                    "segment_count": len(segments),
                    "non_whitespace_chars": sum(1 for char in combined_text if not char.isspace()),
                    "text_sha256": _sha256_text(combined_text),
                    "timestamp_checks": _timestamp_checks(segments, clip.duration),
                }
            )
        process_elapsed = time.monotonic() - process_started
        resource = _resource_snapshot(torch_module, cuda_available)
        _atomic_json(destination / TRANSCRIPTS_NAME, {"schema": 1, "clips": transcripts}, destination)
        summary = _base_summary(
            candidate=candidate,
            model_revision=model_revision,
            model_path_hash=model_hash,
            fixture_hash=fixture_hash,
            repo_root=Path(repo_root).resolve(),
        )
        summary.update(
            {
                "clips": clip_summaries,
                "resource": resource,
                "load_elapsed": load_elapsed,
                "process_elapsed": process_elapsed,
                "status": "ok",
            }
        )
        _atomic_json(destination / SUMMARY_NAME, summary, destination)
        return 0
    except Exception as exc:
        if destination is None:
            return 1
        try:
            summary = _base_summary(
                candidate=candidate,
                model_revision=model_revision,
                model_path_hash=model_hash,
                fixture_hash=fixture_hash,
                repo_root=Path(repo_root).resolve(),
            )
            summary.update({"status": "failed", "error_type": type(exc).__name__})
            _atomic_json(destination / SUMMARY_NAME, summary, destination)
        except Exception:
            pass
        return 1


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--candidate", choices=("sensevoice", "qwen3", "funasr_nano"), required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--language", default="ja")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--force", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.candidate == "qwen3" and args.model_dir is not None:
        parser.error("--model-dir is only valid with sensevoice")
    return run_benchmark(
        args.fixture_dir,
        args.output_dir,
        candidate=args.candidate,
        model_path=args.model_path,
        model_revision=args.model_revision,
        language=args.language,
        force=args.force,
        model_dir=args.model_dir,
    )


if __name__ == "__main__":
    raise SystemExit(main())
