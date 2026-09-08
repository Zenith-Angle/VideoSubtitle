"""本地模型资源只读发现与校验。

本模块只检查用户提供的 models 目录，不下载、不移动、不修复模型文件。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .errors import ModelAssetError
from .models import ModelAssetStatus


DEFAULT_MODEL_DIR = Path("models")


@dataclass(frozen=True)
class ModelSpec:
    name: str
    provider: str
    relative_path: str
    required_files: tuple[str, ...]


@dataclass(frozen=True)
class AsrPresetSpec:
    name: str
    provider: str
    model_name: str
    required_assets: tuple[str, ...]
    label: str
    description: str


MODEL_SPECS: dict[str, ModelSpec] = {
    "large-v3": ModelSpec("large-v3", "faster-whisper", "large-v3", ("model.bin", "config.json", "tokenizer.json")),
    "large-v3-turbo": ModelSpec(
        name="large-v3-turbo",
        provider="faster-whisper",
        relative_path="large-v3-turbo",
        required_files=("model.bin", "config.json", "tokenizer.json"),
    ),
    "sensevoice": ModelSpec(
        name="sensevoice",
        provider="sensevoice",
        relative_path=r"sensevoice\SenseVoiceSmall",
        required_files=("model.pt", "config.yaml", "tokens.json"),
    ),
    "sensevoice-vad": ModelSpec(
        name="sensevoice-vad",
        provider="sensevoice",
        relative_path=r"sensevoice\speech_fsmn_vad_zh-cn-16k-common-pytorch",
        required_files=("model.pt", "config.yaml"),
    ),
    "nllb-200-distilled-600m-ct2": ModelSpec(
        name="nllb-200-distilled-600m-ct2",
        provider="local_ct2",
        relative_path="nllb-200-distilled-600m-ct2",
        required_files=("model.bin", "config.json", "sentencepiece.bpe.model"),
    ),
    "opus-mt-ja-zh-ct2": ModelSpec(
        name="opus-mt-ja-zh-ct2",
        provider="local_ct2",
        relative_path="opus-mt-ja-zh-ct2",
        required_files=("model.bin", "config.json", "source.spm", "target.spm"),
    ),
}


ASR_PRESET_ORDER = ("large-v3", "large-v3-turbo", "sensevoice-optimized", "whisperx-silero-optimized")

ASR_PRESETS: dict[str, AsrPresetSpec] = {
    "large-v3": AsrPresetSpec("large-v3", "faster-whisper", "large-v3", ("large-v3",),
        "Whisper Large V3", "完整 Whisper Large V3，优先保证对白识别质量。"),
    "large-v3-turbo": AsrPresetSpec(
        name="large-v3-turbo",
        provider="faster-whisper",
        model_name="large-v3-turbo",
        required_assets=("large-v3-turbo",),
        label="large-v3-turbo",
        description="faster-whisper large-v3-turbo，速度优先的识别预设。",
    ),
    "sensevoice-optimized": AsrPresetSpec(
        name="sensevoice-optimized",
        provider="sensevoice",
        model_name="sensevoice",
        required_assets=("sensevoice", "sensevoice-vad"),
        label="SenseVoice 优化版",
        description="SenseVoiceSmall + 本地 VAD + 标签清理 + 字幕级时间轴切分。",
    ),
    "whisperx-silero-optimized": AsrPresetSpec(
        name="whisperx-silero-optimized",
        provider="whisperx",
        model_name="large-v3-turbo",
        required_assets=("large-v3-turbo",),
        label="WhisperX Silero 优化版",
        description="WhisperX + Silero VAD + 本地 large-v3-turbo 模型。",
    ),
}

TRANSLATION_MODEL_NAMES = ("nllb-200-distilled-600m-ct2", "opus-mt-ja-zh-ct2")


def resolve_model_dir(model_dir: str | Path | None = None, *, base_dir: str | Path | None = None) -> Path:
    """解析模型目录。

    相对路径按 base_dir 或当前工作目录解析；返回值只用于读取，不创建目录。
    """

    raw = Path(model_dir) if model_dir else DEFAULT_MODEL_DIR
    if raw.is_absolute():
        return raw
    root = Path(base_dir) if base_dir else Path.cwd()
    return (root / raw).resolve()


def _find_required_file(root: Path, filename: str) -> Path | None:
    direct = root / filename
    if direct.exists():
        return direct
    # faster-whisper 的 HuggingFace 缓存会把真实文件放在 snapshots 子目录下。
    for child in root.rglob(filename):
        if child.is_file():
            return child
    return None


def check_model_asset(model_dir: str | Path | None, model_name: str) -> ModelAssetStatus:
    spec = MODEL_SPECS.get(model_name)
    if spec is None:
        raise ModelAssetError(f"未知模型规格：{model_name}")

    root = resolve_model_dir(model_dir) / spec.relative_path
    missing = [item for item in spec.required_files if _find_required_file(root, item) is None]
    return ModelAssetStatus(
        name=spec.name,
        path=root,
        available=root.exists() and not missing,
        missing_files=missing,
        provider=spec.provider,
        details={"required_files": list(spec.required_files)},
    )


def check_asr_preset_asset(model_dir: str | Path | None, preset_name: str) -> ModelAssetStatus:
    """检查一个 ASR 预设所需的全部本地资产。

    ASR preset 是用户可选项；底层可能复用一个或多个模型目录，例如
    SenseVoice 优化版同时依赖主模型和本地 VAD 模型。
    """

    preset = resolve_asr_preset(preset_name)
    statuses = [check_model_asset(model_dir, asset_name) for asset_name in preset.required_assets]
    missing: list[str] = []
    for status in statuses:
        missing.extend(f"{status.name}:{item}" for item in status.missing_files)
    first_path = statuses[0].path if statuses else resolve_model_dir(model_dir)
    return ModelAssetStatus(
        name=preset.name,
        path=first_path,
        available=bool(statuses) and all(status.available for status in statuses),
        missing_files=missing,
        provider=preset.provider,
        details={
            "label": preset.label,
            "description": preset.description,
            "model_name": preset.model_name,
            "required_assets": list(preset.required_assets),
        },
    )


def resolve_model_asset_path(model_dir: str | Path | None, model_name: str) -> Path:
    """返回可直接交给运行库加载的模型目录。

    faster-whisper 的本地缓存可能是 HuggingFace snapshots 布局，外层目录
    只包含 blobs/refs/snapshots。CTranslate2 需要拿到实际包含 model.bin 的
    snapshot 目录，否则会报 Unable to open file 'model.bin'。
    """

    spec = MODEL_SPECS.get(model_name)
    if spec is None:
        raise ModelAssetError(f"未知模型规格：{model_name}")
    root = resolve_model_dir(model_dir) / spec.relative_path
    found = [_find_required_file(root, item) for item in spec.required_files]
    missing = [item for item, path in zip(spec.required_files, found) if path is None]
    if missing:
        raise ModelAssetError(
            f"本地模型 {model_name} 不完整：缺少 {'、'.join(missing)}；路径：{root}"
        )
    parents = {path.parent for path in found if path is not None}
    if len(parents) == 1:
        return parents.pop()
    return root


def check_all_model_assets(model_dir: str | Path | None = None) -> list[ModelAssetStatus]:
    return [
        *(check_asr_preset_asset(model_dir, name) for name in ASR_PRESET_ORDER),
        *(check_model_asset(model_dir, name) for name in TRANSLATION_MODEL_NAMES),
    ]


def require_model_asset(model_dir: str | Path | None, model_name: str) -> Path:
    """返回模型根目录；缺文件时抛出中文错误，禁止静默下载。"""
    return resolve_model_asset_path(model_dir, model_name)


def resolve_asr_preset(
    preset_name: str | None = None,
    *,
    engine: str | None = None,
    model: str | None = None,
) -> AsrPresetSpec:
    """把新旧 ASR 配置统一解析为正式 preset 之一。"""

    normalized = (preset_name or "").strip().lower().replace("_", "-")
    if normalized in ASR_PRESETS:
        return ASR_PRESETS[normalized]

    engine_normalized = (engine or "").strip().lower().replace("_", "-")
    model_normalized = (model or "").strip().lower().replace("_", "-")
    if model_normalized == "large-v3":
        return ASR_PRESETS["large-v3"]
    if engine_normalized == "sensevoice" or model_normalized in {"sensevoice", "sensevoicesmall"}:
        return ASR_PRESETS["sensevoice-optimized"]
    if engine_normalized == "whisperx":
        return ASR_PRESETS["whisperx-silero-optimized"]
    return ASR_PRESETS["large-v3-turbo"]


def asr_config_for_preset(preset_name: str | None = None, *, engine: str | None = None, model: str | None = None) -> dict[str, str]:
    preset = resolve_asr_preset(preset_name, engine=engine, model=model)
    return {
        "preset": preset.name,
        "asr_preset": preset.name,
        "engine": preset.provider,
        "model": preset.model_name,
    }
