from __future__ import annotations

from typing import Protocol

from .enums import TaskStage
from .models import SubtitleSegment


class ASRProvider(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def supported_languages(self) -> list[str]: ...

    def transcribe(
        self,
        audio_path: str,
        options: dict,
        progress_callback=None,
    ) -> list[SubtitleSegment]: ...


class TranslationClient(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def model(self) -> str: ...

    @property
    def supports_context(self) -> bool: ...

    @property
    def max_parallel_requests(self) -> int | None: ...

    def translate_batch(
        self,
        segments: list[dict],
        glossary: dict[str, str] | None = None,
        context: list[dict] | None = None,
    ) -> list[dict]: ...


class TaskCallbacks(Protocol):
    def on_stage(self, stage: TaskStage, detail: str = "") -> None: ...

    def on_progress(
        self,
        overall: int,
        stage_pct: int,
        detail: str,
        extra: dict | None = None,
    ) -> None: ...

    def on_error(self, message: str) -> None: ...

    def should_stop(self) -> bool: ...

    def should_pause(self) -> bool: ...

    def on_batch_complete(self, result_map: dict[int, str]) -> None: ...
