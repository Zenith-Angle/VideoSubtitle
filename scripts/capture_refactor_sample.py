"""Capture immutable timed ASR evidence for the full refactor acceptance sample."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from video_subtitle.infra.asr_providers import FasterWhisperProvider
from video_subtitle.infra.models import AsrOptions
from video_subtitle.utils.file_utils import atomic_write_text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("media", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", type=Path, default=Path("models"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    wav = args.output / "audio.wav"
    started = time.monotonic()
    with args.media.open("rb") as handle:
        source_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    metadata = {"source": str(args.media.resolve()), "sha256": source_hash,
                "model": "large-v3", "language": "ja", "compute_type": "int8_float16"}
    atomic_write_text(args.output / "source.json", json.dumps(metadata, ensure_ascii=False, indent=2))
    if not wav.exists():
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(args.media),
                        "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav)], check=True)
    def progress(pct, detail, extra=None):
        print(f"{pct}% {detail}", flush=True)
        atomic_write_text(args.output / "progress.json", json.dumps({"progress": pct,
                          "detail": detail, "elapsed": time.monotonic() - started, **(extra or {})}))
    def checkpoint(segments, start, end):
        atomic_write_text(args.output / f"window-{int(start):06d}.json",
                          json.dumps([asdict(s) for s in segments], ensure_ascii=False))
    provider = FasterWhisperProvider(args.models)
    try:
        transcript = provider.transcribe(wav, AsrOptions(model_name="large-v3", language="ja",
            device="cuda", compute_type="int8_float16", beam_size=5, vad_filter=True,
            progress_callback=progress, segment_callback=checkpoint,
            extra={"word_timestamps": True, "condition_on_previous_text": False}))
        atomic_write_text(args.output / "transcript.json", json.dumps(asdict(transcript), ensure_ascii=False))
        print(json.dumps({"segments": len(transcript.segments), "duration": transcript.duration,
                          "elapsed": time.monotonic() - started}), flush=True)
    finally:
        provider.close()


if __name__ == "__main__":
    main()
