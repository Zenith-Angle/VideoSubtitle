from __future__ import annotations

from enum import StrEnum


class TaskStage(StrEnum):
    PENDING = "pending"
    EXTRACTING_AUDIO = "extracting_audio"
    TRANSCRIBING = "transcribing"
    ASR_RECONCILING = "asr_reconciling"
    POST_PROCESSING = "post_processing"
    WRITING_ORIGINAL = "writing_original"
    TRANSLATING = "translating"
    WRITING_TRANSLATED = "writing_translated"
    CLEANING = "cleaning"
    FINISHED = "finished"
    FAILED = "failed"
    CANCELLED = "cancelled"
    PAUSED = "paused"
    NEEDS_ATTENTION = "needs_attention"


class TaskStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    PAUSED = "paused"
    NEEDS_ATTENTION = "needs_attention"
    FINISHED = "finished"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ASREngine(StrEnum):
    FASTER_WHISPER = "faster-whisper"
    SENSEVOICE = "sensevoice"
    WHISPERX = "whisperx"


class InputType(StrEnum):
    VIDEO = "video"
    AUDIO = "audio"
    SUBTITLE = "subtitle"
