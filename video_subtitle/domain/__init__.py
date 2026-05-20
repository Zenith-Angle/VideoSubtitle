"""领域层导出。"""

from __future__ import annotations

from .enums import ASREngine, TaskStage, TaskStatus
from .models import SubtitleSegment, TaskProgress, TaskResult

__all__ = [
    "ASREngine",
    "SubtitleSegment",
    "TaskProgress",
    "TaskResult",
    "TaskStage",
    "TaskStatus",
]
