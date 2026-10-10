from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic
from typing import Any

from .enums import TaskStage, TaskStatus


@dataclass(slots=True)
class SubtitleSegment:
    index: int
    start: float
    end: float
    text: str
    language: str = "auto"
    translation: str = ""
    source_ids: tuple[int, ...] = ()
    timing_spans: tuple[tuple[float, float], ...] = ()

    def __post_init__(self) -> None:
        if not self.source_ids:
            self.source_ids = (self.index,)

    def as_translation_item(self) -> dict[str, Any]:
        return {"id": self.index, "text": self.text}


@dataclass(slots=True)
class TaskProgress:
    stage: TaskStage = TaskStage.PENDING
    status: TaskStatus = TaskStatus.PENDING
    overall_progress: int = 0
    stage_progress: int = 0
    detail: str = ""
    total_segments: int = 0
    translated_count: int = 0
    processed_seconds: float | None = None
    duration_seconds: float | None = None
    updated_at: float = field(default_factory=monotonic)

    def to_message(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "stage_name": self.stage.value,
            "stage_detail": self.detail,
            "overall_progress": self.overall_progress,
            "stage_progress": self.stage_progress,
            "total_segments": self.total_segments,
            "translated_count": self.translated_count,
            "processed_seconds": self.processed_seconds,
            "duration_seconds": self.duration_seconds,
        }


@dataclass(slots=True)
class TaskResult:
    original_srt: Path | None
    chinese_srt: Path
    language: str
    segment_count: int
    elapsed: float
    warnings: list[str] = field(default_factory=list)
    processing_summary: dict[str, Any] = field(default_factory=dict)
    selected_asr_model: str | None = None
    selected_translation_model: str | None = None
