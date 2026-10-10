"""Subtitle evidence and serialization. No model is allowed to alter timing."""
from __future__ import annotations

import json
import math
from typing import Any, Mapping, Sequence

from .models import SubtitleSegment

DOCUMENT_SCHEMA = "subtitle-document-v2"


def document_from_segments(segments: Sequence[SubtitleSegment], *, schema_version: str = DOCUMENT_SCHEMA) -> dict[str, Any]:
    cues = []
    for i, segment in enumerate(segments, 1):
        start, end = round(segment.start * 1000), round(segment.end * 1000)
        if start < 0 or end <= start or not segment.text.strip():
            raise ValueError(f"字幕 {i} 的文本或时间无效")
        cues.append({"id": i, "start_ms": start, "end_ms": end, "text": segment.text.strip(),
                     "source_ids": list(segment.source_ids),
                     "timing_spans": [[round(a * 1000), round(b * 1000)] for a, b in segment.timing_spans]})
    return {"schema_version": schema_version, "cues": cues}


def parse_document(value: object, *, language: str, schema_version: str | None = None):
    if not isinstance(value, dict) or not isinstance(value.get("cues"), list):
        raise ValueError("字幕文档必须包含 cues 数组")
    if schema_version and value.get("schema_version") != schema_version:
        raise ValueError("字幕文档 schema_version 不匹配")
    result = []
    for i, cue in enumerate(value["cues"], 1):
        if not isinstance(cue, dict):
            raise ValueError(f"字幕 {i} 必须是对象")
        start, end = cue.get("start_ms"), cue.get("end_ms")
        if any(isinstance(n, bool) or not isinstance(n, (int, float)) or not math.isfinite(n) for n in (start, end)):
            raise ValueError(f"字幕 {i} 时间必须是有限数值")
        text = cue.get("text")
        if start < 0 or end <= start or not isinstance(text, str) or not text.strip():
            raise ValueError(f"字幕 {i} 的文本或时间无效")
        ids = cue.get("source_ids") or [i]
        if not isinstance(ids, list) or any(type(n) is not int or n < 1 for n in ids):
            raise ValueError(f"字幕 {i} 来源编号无效")
        spans = cue.get("timing_spans") or []
        if not isinstance(spans, list) or any(not isinstance(p, list) or len(p) != 2 or
            any(type(n) not in (float, int) or not math.isfinite(n) for n in p) or
            p[0] < start or p[1] > end or p[1] < p[0] for p in spans):
            raise ValueError(f"字幕 {i} 的词时间来源无效")
        result.append(SubtitleSegment(i, start / 1000, end / 1000, text.strip(), language,
                                      source_ids=tuple(ids), timing_spans=tuple((a / 1000, b / 1000) for a, b in spans)))
    return document_from_segments(result), tuple(result)


def document_json(document: Mapping[str, Any]) -> str:
    return json.dumps(document, ensure_ascii=False, indent=2) + "\n"


def parse_document_text(text: str, *, language: str, **kwargs):
    return parse_document(json.loads(text), language=language, **kwargs)
