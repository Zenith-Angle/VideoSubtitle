"""Run local ASR models against a prepared, fixed audio fixture.

This runner deliberately accepts only an existing fixture.  It never downloads
models, performs VAD, or splits a clip into additional utterances.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
import wave
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

SCRIPT_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPT_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_REPO_ROOT))

from scripts.prepare_asr_benchmark import (  # noqa: E402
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
PROFILES = (
    "sensevoice",
    "faster-whisper",
    "transformers-whisper",
    "transformers-ctc",
    "sherpa-onnx-ctc",
    "sherpa-onnx-transducer",
    "sherpa-onnx-qwen3",
)
TIMESTAMP_ORIGINS = {"model_native", "ctc_window", "vad_window", "unknown"}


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
    manifest_sha256: str
    clips: tuple[FixtureClip, ...]


@dataclass(frozen=True)
class TranscriptSegment:
    start: float
    end: float
    text: str
    language: str
    timestamp_origin: str = "unknown"
    timestamp_valid: bool = True


class CandidateAdapter(Protocol):
    def load(self) -> None:
        """Load weights exactly once."""

    def transcribe(self, audio_path: Path, duration: float) -> list[TranscriptSegment]:
        """Transcribe one complete fixture clip."""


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
    root = validate_output_dir(Path(fixture_dir), repo_root=repo_root)
    manifest_path = root / MANIFEST_NAME
    if manifest_path.resolve(strict=False).parent != root or not manifest_path.is_file():
        raise BenchmarkError("fixture manifest is missing")
    manifest_hash = _sha256(manifest_path)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise BenchmarkError("fixture manifest is invalid") from exc

    top = _require_keys(
        manifest,
        {"schema_version", "video", "clips", "tools", "generated_at"},
        {"schema_version", "video", "clips", "tools", "generated_at", "git_head"},
        "manifest",
    )
    if top["schema_version"] != 1 or not isinstance(top["generated_at"], str):
        raise BenchmarkError("fixture manifest schema is unsupported")
    video = _require_keys(top["video"], {"sha256", "bytes", "duration"}, {"sha256", "bytes", "duration"}, "video")
    _validate_sha(video["sha256"], "video hash")
    if not isinstance(video["bytes"], int) or isinstance(video["bytes"], bool) or video["bytes"] < 0:
        raise BenchmarkError("invalid fixture video bytes")
    if not _is_number(video["duration"]) or float(video["duration"]) <= 0:
        raise BenchmarkError("invalid fixture video duration")
    tools = _require_keys(top["tools"], {"ffmpeg", "ffprobe"}, {"ffmpeg", "ffprobe"}, "tools")
    if not all(isinstance(tools[key], str) and tools[key] for key in ("ffmpeg", "ffprobe")):
        raise BenchmarkError("invalid fixture tool versions")
    if not isinstance(top["clips"], list) or not top["clips"]:
        raise BenchmarkError("fixture clips are missing")

    clip_values: list[Clip] = []
    clips: list[FixtureClip] = []
    allowed_clip_keys = {"label", "start", "end", "duration", "file", "sha256", "bytes", "audio"}
    for item in top["clips"]:
        clip = _require_keys(item, allowed_clip_keys, allowed_clip_keys, "clip")
        if not isinstance(clip["label"], str):
            raise BenchmarkError("invalid fixture clip label")
        if not all(_is_number(clip[key]) for key in ("start", "end", "duration")):
            raise BenchmarkError("invalid fixture clip timing")
        start, end, duration = (float(clip[key]) for key in ("start", "end", "duration"))
        if duration != end - start:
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
        clips.append(FixtureClip(clip["label"], start, end, duration, path, audio_hash, int(clip["bytes"])))
    validate_clips(clip_values, float(video["duration"]))
    return Fixture(root, manifest_hash, tuple(clips))


def _safe_float(value: Any, fallback: float = 0.0) -> tuple[float, bool]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return fallback, False
    return (number, True) if math.isfinite(number) else (fallback, False)


def _valid_timestamp(start: float, end: float, duration: float) -> bool:
    return math.isfinite(start) and math.isfinite(end) and 0 <= start < end <= duration


def _value(item: Any, key: str, default: Any = None) -> Any:
    if isinstance(item, dict):
        return item.get(key, default)
    return getattr(item, key, default)


def _normalise_segments(raw: Any, duration: float, language: str, default_origin: str = "unknown") -> list[TranscriptSegment]:
    if raw is None:
        return []
    if isinstance(raw, str):
        return [TranscriptSegment(0.0, duration, raw, language, default_origin, True)] if raw else []
    values = raw if isinstance(raw, (list, tuple)) else [raw]
    result: list[TranscriptSegment] = []
    for item in values:
        text = str(_value(item, "text", "") or "")
        if not text:
            continue
        start, start_ok = _safe_float(_value(item, "start"), 0.0)
        end, end_ok = _safe_float(_value(item, "end"), duration)
        origin = str(_value(item, "timestamp_origin", default_origin) or default_origin)
        if origin not in TIMESTAMP_ORIGINS:
            origin = default_origin if default_origin in TIMESTAMP_ORIGINS else "unknown"
        valid = start_ok and end_ok and _valid_timestamp(start, end, duration)
        result.append(TranscriptSegment(start, end, text, str(_value(item, "language", language) or language), origin, valid))
    return result


def _native_token_segments(tokens: Any, timestamps: Any, duration: float, language: str) -> list[TranscriptSegment]:
    """Map sherpa token/timestamp arrays without pretending they are VAD cues."""
    if not isinstance(tokens, (list, tuple)) or not isinstance(timestamps, (list, tuple)):
        return []
    result: list[TranscriptSegment] = []
    for index, token in enumerate(tokens):
        text = str(token or "")
        if not text or index >= len(timestamps):
            continue
        start, start_ok = _safe_float(timestamps[index])
        next_value = timestamps[index + 1] if index + 1 < len(timestamps) else start + 0.01
        end, end_ok = _safe_float(next_value, start + 0.01)
        start = min(duration, max(0.0, start))
        end = min(duration, max(start, end))
        result.append(TranscriptSegment(start, end, text, language, "model_native", start_ok and end_ok and _valid_timestamp(start, end, duration)))
    return result


def _read_wav(path: Path, padding_seconds: float = 0.0) -> tuple[Any, int]:
    with wave.open(str(path), "rb") as handle:
        sample_rate = handle.getframerate()
        channels = handle.getnchannels()
        sample_width = handle.getsampwidth()
        frames = handle.readframes(handle.getnframes())
    if sample_rate != 16000 or channels != 1 or sample_width != 2:
        raise BenchmarkError("fixture audio specification is unsupported")
    try:
        import numpy as np

        samples: Any = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        if padding_seconds > 0:
            pad = np.zeros(int(round(sample_rate * padding_seconds)), dtype=np.float32)
            samples = np.concatenate((pad, samples, pad))
        return samples, sample_rate
    except ImportError:
        import array

        values = array.array("h")
        values.frombytes(frames)
        samples = [value / 32768.0 for value in values]
        if padding_seconds > 0:
            count = int(round(sample_rate * padding_seconds))
            samples = [0.0] * count + samples + [0.0] * count
        return samples, sample_rate


class FasterWhisperAdapter:
    def __init__(self, model_path: Path, language: str, device: str, beam_size: int) -> None:
        self.model_path, self.language, self.device, self.beam_size = model_path, language, device, beam_size
        self.model: Any | None = None

    def load(self) -> None:
        if self.model is not None:
            return
        from faster_whisper import WhisperModel

        self.model = WhisperModel(str(self.model_path), device=self.device, local_files_only=True)

    def transcribe(self, audio_path: Path, duration: float) -> list[TranscriptSegment]:
        if self.model is None:
            raise BenchmarkError("candidate model is not loaded")
        raw, _info = self.model.transcribe(
            str(audio_path), language=self.language, task="transcribe", vad_filter=False, beam_size=self.beam_size
        )
        segments: list[TranscriptSegment] = []
        for item in raw:
            start, start_ok = _safe_float(_value(item, "start"))
            end, end_ok = _safe_float(_value(item, "end"), duration)
            text = str(_value(item, "text", "") or "")
            if not text:
                continue
            segments.append(TranscriptSegment(start, end, text, self.language, "model_native", start_ok and end_ok and _valid_timestamp(start, end, duration)))
        return segments


class SenseVoiceAdapter:
    def __init__(self, model_path: Path, language: str) -> None:
        from video_subtitle.infra.asr_providers import SenseVoiceProvider
        from video_subtitle.infra.models import AsrOptions

        self.provider = SenseVoiceProvider(model_path)
        self.options = AsrOptions(
            model_name="sensevoice",
            language=language,
            extra={"progress_chunk_seconds": 300},
        )
        self.language = language
        self.loaded = False

    def load(self) -> None:
        if self.loaded:
            return
        loader = getattr(self.provider, "_load_model", None)
        if callable(loader):
            loader()
        self.loaded = True

    def transcribe(self, audio_path: Path, duration: float) -> list[TranscriptSegment]:
        transcript = self.provider.transcribe(audio_path, self.options)
        language = str(getattr(transcript, "language", None) or self.language)
        return _normalise_segments(
            getattr(transcript, "segments", None),
            duration,
            language,
            "model_native",
        )


class TransformersWhisperAdapter:
    def __init__(self, model_path: Path, language: str, device: str, trust_remote_code: bool = False) -> None:
        self.model_path, self.language, self.device, self.trust_remote_code = model_path, language, device, trust_remote_code
        self.processor: Any | None = None
        self.model: Any | None = None
        self.torch: Any | None = None
        self.dtype: Any | None = None

    def load(self) -> None:
        if self.model is not None:
            return
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(str(self.model_path), local_files_only=True, trust_remote_code=self.trust_remote_code)
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.dtype = dtype
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            str(self.model_path),
            local_files_only=True,
            trust_remote_code=self.trust_remote_code,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )
        self.model.to(self.device)
        self.model.eval()

    def transcribe(self, audio_path: Path, duration: float) -> list[TranscriptSegment]:
        if self.model is None or self.processor is None or self.torch is None:
            raise BenchmarkError("candidate model is not loaded")
        samples, sample_rate = _read_wav(audio_path)
        inputs = self.processor(samples, sampling_rate=sample_rate, return_tensors="pt", return_attention_mask=True)
        dtype = self.dtype or next(self.model.parameters()).dtype
        inputs = {
            key: value.to(device=self.device, dtype=dtype) if hasattr(value, "is_floating_point") and value.is_floating_point() else value.to(self.device) if hasattr(value, "to") else value
            for key, value in inputs.items()
        }
        generate_kwargs: dict[str, Any] = {
            "language": self.language,
            "task": "transcribe",
            "return_timestamps": True,
        }
        with self.torch.no_grad():
            generated = self.model.generate(**inputs, **generate_kwargs)
        text = str(self.processor.batch_decode(generated, skip_special_tokens=True)[0] or "").strip()
        chunks = _value(generated, "chunks", None)
        if chunks:
            segments = _normalise_segments(chunks, duration, self.language, "model_native")
            if segments:
                return segments
        return [TranscriptSegment(0.0, duration, text, self.language, "unknown", True)] if text else []


class TransformersCtcAdapter:
    def __init__(self, model_path: Path, language: str, device: str, padding_seconds: float = 0.5, trust_remote_code: bool = False) -> None:
        self.model_path, self.language, self.device = model_path, language, device
        self.padding_seconds, self.trust_remote_code = padding_seconds, trust_remote_code
        self.processor: Any | None = None
        self.model: Any | None = None
        self.torch: Any | None = None
        self.dtype: Any | None = None

    def load(self) -> None:
        if self.model is not None:
            return
        import torch
        from transformers import AutoModelForCTC, AutoProcessor

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(str(self.model_path), local_files_only=True, trust_remote_code=self.trust_remote_code)
        # Some custom CTC implementations create positional tensors in fp32 even
        # when weights are cast. Keep CTC inference in fp32 for compatibility.
        dtype = torch.float32
        self.dtype = dtype
        self.model = AutoModelForCTC.from_pretrained(
            str(self.model_path),
            local_files_only=True,
            trust_remote_code=self.trust_remote_code,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )
        self.model.to(self.device)
        self.model.eval()

    def transcribe(self, audio_path: Path, duration: float) -> list[TranscriptSegment]:
        if self.model is None or self.processor is None or self.torch is None:
            raise BenchmarkError("candidate model is not loaded")
        samples, sample_rate = _read_wav(audio_path, self.padding_seconds)
        inputs = self.processor(samples, sampling_rate=sample_rate, return_tensors="pt", padding=True)
        dtype = self.dtype or next(self.model.parameters()).dtype
        inputs = {
            key: value.to(device=self.device, dtype=dtype) if hasattr(value, "is_floating_point") and value.is_floating_point() else value.to(self.device) if hasattr(value, "to") else value
            for key, value in inputs.items()
        }
        with self.torch.no_grad():
            logits = self.model(**inputs).logits
        predicted = logits.argmax(dim=-1)
        text = str(self.processor.batch_decode(predicted)[0] or "").strip()
        return [TranscriptSegment(0.0, duration, text, self.language, "ctc_window", True)] if text else []


def _build_sherpa_recognizer(
    module: Any,
    profile: str,
    model_path: Path,
    tokens: Path | None,
    encoder: Path | None,
    decoder: Path | None,
    joiner: Path | None,
    provider: str,
    conv_frontend: Path | None = None,
    tokenizer: Path | None = None,
) -> Any:
    recognizer_type = getattr(module, "OfflineRecognizer", None)
    if recognizer_type is None:
        raise BenchmarkError("sherpa-onnx recognizer API is unavailable")
    if profile == "sherpa-onnx-ctc":
        if tokens is None:
            raise BenchmarkError("--tokens is required for sherpa CTC")
        factory = getattr(recognizer_type, "from_nemo_ctc", None)
        if not callable(factory):
            raise BenchmarkError("sherpa-onnx NeMo CTC API is unavailable")
        return factory(
            model=str(model_path),
            tokens=str(tokens),
            num_threads=2,
            sample_rate=16000,
            feature_dim=80,
            provider=provider,
        )
    if profile == "sherpa-onnx-qwen3":
        factory = getattr(recognizer_type, "from_qwen3_asr", None)
        if not callable(factory) or conv_frontend is None or encoder is None or decoder is None or tokenizer is None:
            raise BenchmarkError("sherpa-onnx Qwen3-ASR API or model components are unavailable")
        return factory(
            conv_frontend=str(conv_frontend),
            encoder=str(encoder),
            decoder=str(decoder),
            tokenizer=str(tokenizer),
            num_threads=2,
            sample_rate=16000,
            feature_dim=128,
            provider=provider,
            max_total_len=512,
            max_new_tokens=128,
        )
    factory = getattr(recognizer_type, "from_transducer", None)
    if tokens is None:
        raise BenchmarkError("--tokens is required for sherpa transducer")
    if not callable(factory) or encoder is None or decoder is None or joiner is None:
        raise BenchmarkError("sherpa-onnx transducer API is unavailable")
    return factory(
        encoder=str(encoder),
        decoder=str(decoder),
        joiner=str(joiner),
        tokens=str(tokens),
        num_threads=2,
        sample_rate=16000,
        feature_dim=80,
        provider=provider,
    )


class SherpaOnnxAdapter:
    def __init__(self, profile: str, model_path: Path, tokens: Path | None, device: str, encoder: Path | None = None, decoder: Path | None = None, joiner: Path | None = None, provider: str = "cpu", conv_frontend: Path | None = None, tokenizer: Path | None = None) -> None:
        self.profile, self.model_path, self.tokens, self.device = profile, model_path, tokens, device
        self.encoder, self.decoder, self.joiner, self.provider = encoder, decoder, joiner, provider
        self.conv_frontend, self.tokenizer = conv_frontend, tokenizer
        self.module: Any | None = None
        self.recognizer: Any | None = None

    def load(self) -> None:
        if self.recognizer is not None:
            return
        import sherpa_onnx

        self.module = sherpa_onnx
        self.recognizer = _build_sherpa_recognizer(
            self.module,
            self.profile,
            self.model_path,
            self.tokens,
            self.encoder,
            self.decoder,
            self.joiner,
            self.provider,
            self.conv_frontend,
            self.tokenizer,
        )

    def transcribe(self, audio_path: Path, duration: float) -> list[TranscriptSegment]:
        if self.recognizer is None:
            raise BenchmarkError("candidate model is not loaded")
        samples, sample_rate = _read_wav(audio_path)
        stream = self.recognizer.create_stream()
        if self.profile == "sherpa-onnx-qwen3":
            set_option = getattr(stream, "set_option", None)
            if not callable(set_option):
                raise BenchmarkError("installed sherpa-onnx cannot set the Qwen3-ASR language hint")
            set_option("language", "Japanese")
        stream.accept_waveform(sample_rate, samples)
        decode = getattr(self.recognizer, "decode_stream", None)
        if callable(decode):
            decode(stream)
        result = getattr(stream, "result", None)
        text = str(_value(result, "text", "") or "")
        native_segments = _value(result, "segments", None)
        if native_segments:
            segments = _normalise_segments(native_segments, duration, "ja", "model_native")
            if segments:
                return segments
        native_tokens = _value(result, "tokens", None)
        native_timestamps = _value(result, "timestamps", None)
        token_segments = _native_token_segments(native_tokens, native_timestamps, duration, "ja")
        if token_segments:
            return token_segments
        origin = "unknown" if self.profile == "sherpa-onnx-qwen3" else "ctc_window"
        return [TranscriptSegment(0.0, duration, text, "ja", origin, True)] if text else []


def _validate_model_path(path: Path, *, repo_root: Path, name: str = "model path") -> Path:
    candidate = Path(path).expanduser().resolve(strict=False)
    repo = Path(repo_root).expanduser().resolve()
    allowed_roots = ((repo / "models").resolve(strict=False), (repo / "cache").resolve(strict=False))
    if not any(candidate == root or root in candidate.parents for root in allowed_roots):
        raise BenchmarkError(f"{name} must be inside repository models or cache")
    return candidate


def build_adapter(profile: str, model_path: Path, language: str, *, device: str = "cpu", beam_size: int = 5, provider: str = "cpu", trust_remote_code: bool = False, ctc_padding: float = 0.5, tokens: Path | None = None, encoder: Path | None = None, decoder: Path | None = None, joiner: Path | None = None, conv_frontend: Path | None = None, tokenizer: Path | None = None) -> CandidateAdapter:
    if profile == "sensevoice":
        return SenseVoiceAdapter(model_path, language)
    if profile == "faster-whisper":
        return FasterWhisperAdapter(model_path, language, device, beam_size)
    if profile == "transformers-whisper":
        return TransformersWhisperAdapter(model_path, language, device, trust_remote_code)
    if profile == "transformers-ctc":
        return TransformersCtcAdapter(model_path, language, device, ctc_padding, trust_remote_code)
    if profile in {"sherpa-onnx-ctc", "sherpa-onnx-transducer", "sherpa-onnx-qwen3"}:
        if profile == "sherpa-onnx-qwen3":
            if any(component is None for component in (conv_frontend, encoder, decoder, tokenizer)):
                raise BenchmarkError("--conv-frontend, --encoder, --decoder, and --tokenizer are required for sherpa Qwen3-ASR")
            return SherpaOnnxAdapter(profile, model_path, None, device, encoder, decoder, None, provider, conv_frontend, tokenizer)
        if tokens is None:
            raise BenchmarkError("--tokens is required for sherpa profiles")
        if profile == "sherpa-onnx-transducer" and (encoder is None or decoder is None or joiner is None):
            raise BenchmarkError("--encoder, --decoder, and --joiner are required for sherpa transducer")
        return SherpaOnnxAdapter(profile, model_path, tokens, device, encoder, decoder, joiner, provider)
    raise BenchmarkError("unsupported profile")


def _compact_text(value: str) -> str:
    return re.sub(r"\s+", "", value)


def _max_same_char_run(value: str) -> int:
    longest = current = 0
    previous = None
    for char in value:
        if char == previous:
            current += 1
        else:
            previous, current = char, 1
        longest = max(longest, current)
    return longest


def _duplicate_8gram_ratio(value: str) -> float:
    compact = _compact_text(value)
    if len(compact) < 8:
        return 0.0
    grams = [compact[index : index + 8] for index in range(len(compact) - 7)]
    counts: dict[str, int] = {}
    for gram in grams:
        counts[gram] = counts.get(gram, 0) + 1
    repeated = sum(count for count in counts.values() if count > 1)
    return repeated / len(grams)


def _structure_risks(segments: Sequence[TranscriptSegment]) -> dict[str, Any]:
    texts = [_compact_text(segment.text) for segment in segments]
    combined = "".join(texts)
    adjacent_duplicate = any(texts[index] and texts[index] == texts[index - 1] for index in range(1, len(texts)))
    return {
        "empty_output": not bool(combined),
        "duplicate_8gram_ratio": _duplicate_8gram_ratio(combined),
        "max_same_character_run": _max_same_char_run(combined),
        "adjacent_substantive_repeat": adjacent_duplicate,
    }


def _timestamp_checks(segments: Sequence[TranscriptSegment], duration: float) -> dict[str, bool]:
    valid = all(segment.timestamp_valid and _valid_timestamp(segment.start, segment.end, duration) for segment in segments)
    monotonic = all(previous.start <= current.start and previous.end <= current.end for previous, current in zip(segments, segments[1:]))
    non_overlapping = all(previous.end <= current.start for previous, current in zip(segments, segments[1:]))
    return {
        "valid": valid,
        "monotonic": monotonic,
        "non_overlapping": non_overlapping,
        "within_clip": all(_valid_timestamp(segment.start, segment.end, duration) for segment in segments),
    }


def _resource_snapshot(device: str) -> dict[str, Any]:
    result: dict[str, Any] = {"rss_bytes": None, "process_rss_bytes": None, "nvidia": None, "device": device}
    try:
        import psutil

        result["rss_bytes"] = int(psutil.Process(os.getpid()).memory_info().rss)
        result["process_rss_bytes"] = result["rss_bytes"]
    except Exception:
        pass
    try:
        completed = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=False, shell=False, timeout=2)
        if completed.returncode == 0:
            result["nvidia"] = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    except Exception:
        pass
    return result


def _dependency_versions() -> dict[str, str | None]:
    packages = ("faster-whisper", "transformers", "torch", "sherpa-onnx", "numpy", "psutil")
    return {package: (importlib.metadata.version(package) if _package_available(package) else None) for package in packages}


def _package_available(package: str) -> bool:
    try:
        importlib.metadata.version(package)
        return True
    except Exception:
        return False


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _atomic_json(path: Path, payload: dict[str, Any], output_dir: Path) -> None:
    fd, temporary = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".tmp", dir=output_dir)
    temporary_path = Path(temporary)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=True, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    except (OSError, TypeError, ValueError) as exc:
        try:
            temporary_path.unlink()
        except FileNotFoundError:
            pass
        raise BenchmarkError("cannot write benchmark output") from exc


def _base_summary(profile: str, model_revision: str, model_path: Path, fixture_hash: str | None, repo_root: Path) -> dict[str, Any]:
    result: dict[str, Any] = {
        "schema": 1,
        "profile": profile,
        "model_revision": model_revision,
        "model_path_fingerprint": _sha256_text(str(model_path)),
        "fixture_manifest_sha256": fixture_hash,
        "generated_at": _utc_now(),
        "dependencies": _dependency_versions(),
    }
    head = _git_head(repo_root)
    if head is not None:
        result["git_head"] = head
    return result


def run_benchmark(fixture_dir: Path, output_dir: Path, *, profile: str, model_path: Path, model_revision: str, language: str = "ja", device: str = "cpu", provider: str = "cpu", force: bool = False, warmup_runs: int = 1, timed_runs: int = 2, beam_size: int = 5, trust_remote_code: bool = False, ctc_padding: float = 0.5, tokens: Path | None = None, encoder: Path | None = None, decoder: Path | None = None, joiner: Path | None = None, conv_frontend: Path | None = None, tokenizer: Path | None = None, repo_root: Path = REPO_ROOT, adapter_factory: Callable[..., CandidateAdapter] | None = None) -> int:
    destination: Path | None = None
    fixture_hash: str | None = None
    safe_model_path = Path(model_path).expanduser().resolve(strict=False)
    try:
        destination = validate_output_dir(Path(output_dir), repo_root=repo_root)
        if profile not in PROFILES:
            raise BenchmarkError("unsupported profile")
        if language != "ja":
            raise BenchmarkError("language must be ja")
        if warmup_runs < 0 or timed_runs <= 0 or beam_size <= 0 or ctc_padding < 0:
            raise BenchmarkError("run counts and numeric options are invalid")
        safe_model_path = _validate_model_path(safe_model_path, repo_root=repo_root)
        component_paths: dict[str, Path | None] = {}
        for name, value in (("tokens", tokens), ("encoder", encoder), ("decoder", decoder), ("joiner", joiner), ("conv_frontend", conv_frontend), ("tokenizer", tokenizer)):
            component_paths[name] = _validate_model_path(value, repo_root=repo_root, name=f"{name} path") if value is not None else None
        if profile.startswith("sherpa-onnx"):
            if profile != "sherpa-onnx-qwen3" and component_paths["tokens"] is None:
                raise BenchmarkError("--tokens is required for sherpa profiles")
            if profile.endswith("transducer") and any(component_paths[name] is None for name in ("encoder", "decoder", "joiner")):
                raise BenchmarkError("--encoder, --decoder, and --joiner are required for sherpa transducer")
            if profile == "sherpa-onnx-qwen3" and any(component_paths[name] is None for name in ("conv_frontend", "encoder", "decoder", "tokenizer")):
                raise BenchmarkError("Qwen3-ASR model components are incomplete")
        targets = (destination / TRANSCRIPTS_NAME, destination / SUMMARY_NAME)
        if not force and any(path.exists() or path.is_symlink() for path in targets):
            return 1
        fixture = _validate_fixture(fixture_dir, repo_root=repo_root)
        fixture_hash = fixture.manifest_sha256
        factory = adapter_factory or build_adapter
        adapter = factory(profile, safe_model_path, language, device=device, beam_size=beam_size, provider=provider, trust_remote_code=trust_remote_code, ctc_padding=ctc_padding, tokens=component_paths["tokens"], encoder=component_paths["encoder"], decoder=component_paths["decoder"], joiner=component_paths["joiner"], conv_frontend=component_paths["conv_frontend"], tokenizer=component_paths["tokenizer"])
        load_started = time.monotonic()
        adapter.load()
        load_seconds = time.monotonic() - load_started
        total_duration = sum(clip.duration for clip in fixture.clips)
        rounds: list[dict[str, Any]] = []
        final_outputs: list[dict[str, Any]] = []
        for kind, count in (("warmup", warmup_runs), ("timed", timed_runs)):
            for index in range(count):
                before = _resource_snapshot(device)
                started = time.monotonic()
                outputs: list[dict[str, Any]] = []
                for clip in fixture.clips:
                    segments = _normalise_segments(adapter.transcribe(clip.path, clip.duration), clip.duration, language)
                    outputs.append({"label": clip.label, "segments": segments})
                wall_seconds = time.monotonic() - started
                after = _resource_snapshot(device)
                round_info = {"kind": kind, "index": index + 1, "wall_seconds": wall_seconds, "rtf": wall_seconds / total_duration, "resource_start": before, "resource_end": after}
                rounds.append(round_info)
                if kind == "timed":
                    final_outputs = outputs
        timed_wall = [round_info["wall_seconds"] for round_info in rounds if round_info["kind"] == "timed"]
        median_wall = statistics.median(timed_wall)
        volatility = (statistics.pstdev(timed_wall) / median_wall) if median_wall else 0.0
        transcript_clips: list[dict[str, Any]] = []
        clip_summaries: list[dict[str, Any]] = []
        for clip, output in zip(fixture.clips, final_outputs):
            segments: list[TranscriptSegment] = output["segments"]
            transcript_clips.append({"label": clip.label, "segments": [{"start": segment.start, "end": segment.end, "text": segment.text, "language": segment.language, "timestamp_origin": segment.timestamp_origin} for segment in segments]})
            origins = {segment.timestamp_origin for segment in segments}
            combined = "\n".join(segment.text for segment in segments)
            characters = sum(1 for char in combined if not char.isspace())
            clip_origin = next(iter(origins)) if len(origins) == 1 else "unknown"
            clip_summaries.append({"label": clip.label, "characters": characters, "non_whitespace_chars": characters, "segment_count": len(segments), "timestamp_origin": clip_origin, "timestamp_origins": sorted(origins), "timestamp_checks": _timestamp_checks(segments, clip.duration), "structure_risks": _structure_risks(segments), "text_sha256": _sha256_text(combined)})
        summary = _base_summary(profile, model_revision, safe_model_path, fixture_hash, Path(repo_root).resolve())
        summary.update({"status": "ok", "load_seconds": load_seconds, "timing": {"warmup_runs": warmup_runs, "timed_runs": timed_runs, "rounds": rounds, "median_wall_seconds": median_wall, "volatility": volatility}, "resources": [{"kind": item["kind"], "index": item["index"], "start": item["resource_start"], "end": item["resource_end"]} for item in rounds], "clips": clip_summaries})
        _atomic_json(destination / TRANSCRIPTS_NAME, {"schema": 1, "clips": transcript_clips}, destination)
        _atomic_json(destination / SUMMARY_NAME, summary, destination)
        return 0
    except Exception as exc:
        if destination is not None:
            try:
                summary = _base_summary(profile, model_revision, safe_model_path, fixture_hash, Path(repo_root).resolve())
                summary.update({"status": "failed", "error_type": type(exc).__name__})
                _atomic_json(destination / SUMMARY_NAME, summary, destination)
            except Exception:
                pass
        return 1


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--profile", choices=PROFILES, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--language", choices=("ja",), default="ja")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--provider", default="cpu")
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--ctc-padding", type=float, default=0.5)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--timed-runs", type=int, default=2)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--ctc-model", "--ctc-model-path", dest="ctc_model", type=Path)
    parser.add_argument("--tokens", "--tokens-path", dest="tokens", type=Path)
    parser.add_argument("--encoder", "--encoder-path", dest="encoder", type=Path)
    parser.add_argument("--decoder", "--decoder-path", dest="decoder", type=Path)
    parser.add_argument("--joiner", "--joiner-path", dest="joiner", type=Path)
    parser.add_argument("--conv-frontend", "--conv-frontend-path", dest="conv_frontend", type=Path)
    parser.add_argument("--tokenizer", "--tokenizer-path", dest="tokenizer", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    model_path = args.ctc_model if args.profile == "sherpa-onnx-ctc" and args.ctc_model is not None else args.model_path
    if args.warmup_runs < 0 or args.timed_runs <= 0 or args.beam_size <= 0 or args.ctc_padding < 0:
        parser.error("run counts and numeric options are invalid")
    if args.profile.startswith("sherpa-onnx") and args.profile != "sherpa-onnx-qwen3" and args.tokens is None:
        parser.error("--tokens is required for sherpa profiles")
    if args.profile == "sherpa-onnx-transducer" and any(value is None for value in (args.encoder, args.decoder, args.joiner)):
        parser.error("--encoder, --decoder, and --joiner are required for sherpa transducer")
    if args.profile == "sherpa-onnx-qwen3" and any(value is None for value in (args.conv_frontend, args.encoder, args.decoder, args.tokenizer)):
        parser.error("--conv-frontend, --encoder, --decoder, and --tokenizer are required for sherpa Qwen3-ASR")
    return run_benchmark(args.fixture_dir, args.output_dir, profile=args.profile, model_path=model_path, model_revision=args.model_revision, language=args.language, device=args.device, provider=args.provider, force=args.force, warmup_runs=args.warmup_runs, timed_runs=args.timed_runs, beam_size=args.beam_size, trust_remote_code=args.trust_remote_code, ctc_padding=args.ctc_padding, tokens=args.tokens, encoder=args.encoder, decoder=args.decoder, joiner=args.joiner, conv_frontend=args.conv_frontend, tokenizer=args.tokenizer)


if __name__ == "__main__":
    raise SystemExit(main())
