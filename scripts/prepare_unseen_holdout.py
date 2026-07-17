from __future__ import annotations

import argparse
import hashlib
import json
import wave
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


@dataclass(frozen=True, slots=True)
class Interval:
    start: float
    end: float


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_used_intervals(paths: list[Path]) -> tuple[list[Interval], list[dict[str, str]]]:
    intervals: list[Interval] = []
    manifests: list[dict[str, str]] = []
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        clips = data.get("clips")
        if not isinstance(clips, list):
            raise ValueError(f"manifest 缺少 clips: {path}")
        for clip in clips:
            start = float(clip["start"])
            end = float(clip["end"])
            if end <= start:
                raise ValueError(f"manifest 时间区间无效: {path}")
            intervals.append(Interval(start, end))
        manifests.append({"path": str(path), "sha256": sha256_file(path)})
    return intervals, manifests


def overlaps(left: Interval, right: Interval) -> bool:
    return left.start < right.end and right.start < left.end


def speech_overlap_seconds(window: Interval, speech: list[Interval]) -> float:
    return sum(
        max(0.0, min(window.end, item.end) - max(window.start, item.start))
        for item in speech
        if overlaps(window, item)
    )


def rank_key(seed: str, window: Interval) -> str:
    payload = f"{seed}|{window.start:.3f}|{window.end:.3f}"
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def select_windows(
    *,
    duration: float,
    used: list[Interval],
    speech: list[Interval],
    seed: str,
    count: int,
    window_seconds: float,
    grid_seconds: float,
    min_speech_seconds: float,
) -> tuple[list[dict[str, float | str]], list[Interval]]:
    if duration <= 0 or count <= 0 or window_seconds <= 0 or grid_seconds <= 0:
        raise ValueError("抽样参数必须为正数")
    candidates: list[Interval] = []
    start = 0.0
    while start + window_seconds <= duration + 1e-9:
        window = Interval(round(start, 6), round(start + window_seconds, 6))
        if not any(overlaps(window, prior) for prior in used):
            candidates.append(window)
        start += grid_seconds
    ranked = sorted(candidates, key=lambda item: rank_key(seed, item))
    selected: list[dict[str, float | str]] = []
    for window in ranked:
        speech_seconds = speech_overlap_seconds(window, speech)
        if speech_seconds < min_speech_seconds:
            continue
        selected.append(
            {
                "start": window.start,
                "end": window.end,
                "speech_seconds": round(speech_seconds, 3),
                "rank_sha256": rank_key(seed, window),
            }
        )
        if len(selected) == count:
            break
    if len(selected) != count:
        raise RuntimeError(
            f"固定规则仅找到 {len(selected)}/{count} 个有效语音窗口；禁止降低门槛或人工补位"
        )
    return selected, ranked


def read_wav(path: Path) -> tuple[np.ndarray, int, float]:
    with wave.open(str(path), "rb") as source:
        if source.getnchannels() != 1 or source.getsampwidth() != 2:
            raise ValueError("只接受 mono PCM16 WAV")
        sample_rate = source.getframerate()
        samples = np.frombuffer(source.readframes(source.getnframes()), dtype=np.int16)
    return samples.astype(np.float32) / 32768.0, sample_rate, len(samples) / sample_rate


def detect_speech(audio: np.ndarray, sample_rate: int) -> list[Interval]:
    if sample_rate != 16000:
        raise ValueError("Silero VAD 固定要求 16 kHz 音频")
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    timestamps = get_speech_timestamps(
        audio,
        VadOptions(
            threshold=0.5,
            min_speech_duration_ms=250,
            min_silence_duration_ms=500,
            speech_pad_ms=0,
        ),
        sampling_rate=sample_rate,
    )
    return [
        Interval(float(item["start"]) / sample_rate, float(item["end"]) / sample_rate)
        for item in timestamps
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select a deterministic, speech-valid holdout without reading subtitle text."
    )
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--used-manifest", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", required=True)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--window-seconds", type=float, default=30.0)
    parser.add_argument("--grid-seconds", type=float, default=30.0)
    parser.add_argument("--min-speech-seconds", type=float, default=2.0)
    args = parser.parse_args()

    audio, sample_rate, duration = read_wav(args.audio)
    used, used_manifests = load_used_intervals(args.used_manifest)
    speech = detect_speech(audio, sample_rate)
    selected, ranked = select_windows(
        duration=duration,
        used=used,
        speech=speech,
        seed=args.seed,
        count=args.count,
        window_seconds=args.window_seconds,
        grid_seconds=args.grid_seconds,
        min_speech_seconds=args.min_speech_seconds,
    )
    universe_payload = [
        {"start": item.start, "end": item.end, "rank_sha256": rank_key(args.seed, item)}
        for item in ranked
    ]
    report = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "audio": {
            "path": str(args.audio),
            "sha256": sha256_file(args.audio),
            "sample_rate": sample_rate,
            "duration": round(duration, 6),
        },
        "selection": {
            "seed": args.seed,
            "count": args.count,
            "window_seconds": args.window_seconds,
            "grid_seconds": args.grid_seconds,
            "min_speech_seconds": args.min_speech_seconds,
            "vad": {
                "implementation": "faster_whisper.silero_vad_v6",
                "threshold": 0.5,
                "min_speech_duration_ms": 250,
                "min_silence_duration_ms": 500,
                "speech_pad_ms": 0,
            },
            "empty_window_policy": "reject; no threshold lowering or manual replacement",
            "candidate_universe_sha256": hashlib.sha256(
                json.dumps(universe_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest(),
        },
        "used_manifests": used_manifests,
        "selected": selected,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(args.output.suffix + ".tmp")
    temp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(args.output)
    print(
        json.dumps(
            {
                "selected_count": len(selected),
                "candidate_count": len(ranked),
                "manifest_sha256": sha256_file(args.output),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
