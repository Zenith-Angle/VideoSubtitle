"""Provider 间共享的数据结构。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from collections.abc import Callable
from typing import Any, Literal


@dataclass(frozen=True)
class ModelAssetStatus:
    """本地模型只读检查结果。"""

    name: str
    path: Path
    available: bool
    missing_files: list[str] = field(default_factory=list)
    provider: str = ""
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AsrOptions:
    """ASR provider 的最小公共配置。"""

    model_name: str = "large-v3-turbo"
    language: str | None = None
    device: str = "auto"
    compute_type: str = "auto"
    vad_filter: bool = True
    beam_size: int = 5
    progress_callback: Callable[[int, str, dict[str, Any] | None], None] | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AsrSegment:
    """标准化 ASR 切片，时间单位为秒。"""

    start: float
    end: float
    text: str
    confidence: float | None = None
    words: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class AsrTranscript:
    """标准化 ASR 结果。"""

    language: str | None
    duration: float | None
    segments: list[AsrSegment]
    provider: str
    model_name: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TranslationOptions:
    """翻译 provider 的公共配置。"""

    source_language: str = "auto"
    target_language: str = "zh"
    timeout_seconds: float = 60.0
    batch_size: int = 16
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TranslationRequest:
    """翻译批请求，ids 用于字幕行号或业务侧稳定标识。"""

    texts: list[str]
    ids: list[str] = field(default_factory=list)
    options: TranslationOptions = field(default_factory=TranslationOptions)


@dataclass(frozen=True)
class TranslationResponse:
    """翻译批响应。"""

    translations: list[str]
    provider: str
    model: str | None = None
    raw: Any = None


ProviderKind = Literal[
    "local_ct2",
    "ollama",
    "openai_compatible",
    "openai-completions",
    "google",
    "microsoft",
    "mymemory",
]
