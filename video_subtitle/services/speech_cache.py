"""Raw ASR cache, keyed by source content and ASR settings, never translations."""
from __future__ import annotations
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path

from video_subtitle.infra.models import AsrTranscript, AsrSegment
from video_subtitle.utils.file_utils import atomic_write_text


class SpeechCache:
    SCHEMA = "timed-asr-v1"

    def __init__(self, root: Path, source: Path, settings: dict, check_interrupt):
        self.root = root
        digest = hashlib.sha256()
        with source.open("rb") as handle:
            while chunk := handle.read(8 * 1024 * 1024):
                check_interrupt()
                digest.update(chunk)
        self.source_hash = digest.hexdigest()
        self.key = hashlib.sha256(json.dumps([self.SCHEMA, self.source_hash, settings], sort_keys=True).encode()).hexdigest()
        self.path = root / (self.key + ".json")

    @staticmethod
    def validate(data: dict) -> AsrTranscript:
        segments = []
        duration = data.get("duration")
        if duration is not None and (type(duration) not in (float, int) or not math.isfinite(duration) or duration < 0):
            raise ValueError("ASR duration 无效")
        for raw in data["segments"]:
            item = AsrSegment(**raw)
            if (any(type(v) not in (float, int) or not math.isfinite(v) for v in (item.start, item.end))
                or item.start < 0 or item.end <= item.start or not isinstance(item.text, str) or not item.text.strip()
                or (duration and item.end > duration + 1)):
                raise ValueError("ASR 证据时间或文本无效")
            segments.append(item)
        return AsrTranscript(**{**data, "segments": segments})

    def read(self):
        try:
            record = json.loads(self.path.read_text(encoding="utf-8"))
            payload = json.dumps(record["transcript"], ensure_ascii=False, sort_keys=True)
            if record["schema"] != self.SCHEMA or record["key"] != self.key or record["sha256"] != hashlib.sha256(payload.encode()).hexdigest():
                return None
            return self.validate(record["transcript"])
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def write(self, transcript: AsrTranscript):
        data = asdict(transcript)
        self.validate(data)
        payload = json.dumps(data, ensure_ascii=False, sort_keys=True)
        atomic_write_text(self.path, json.dumps({"schema": self.SCHEMA, "key": self.key,
            "sha256": hashlib.sha256(payload.encode()).hexdigest(), "transcript": data}, ensure_ascii=False))
