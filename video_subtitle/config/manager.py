from __future__ import annotations

import copy
import json
import os
import threading
from pathlib import Path
from typing import Any

from video_subtitle.infra.model_assets import ASR_PRESET_ORDER, asr_config_for_preset, check_asr_preset_asset

from .paths import AppPaths
from .workflows import DEEPSEEK_PROFILE_ID, WORKFLOW_MODES, normalize_workflow_mode


LEGACY_AUTOMATIC_TRANSLATION_CHAIN = ["deepseek_flash", "local_ct2_nllb"]
LEGACY_AUTOMATIC_TRANSLATION_TUNING = {
    "style": "natural_subtitle",
    "batch_size": 512,
    "max_batch_chars": 0,
    "context_before": 24,
    "context_after": 6,
    "max_retries": 3,
    "concurrency": 1,
    "context_strategy": "partial",
}
CONSERVATIVE_TRANSLATION_TUNING = {
    "style": "faithful",
    "batch_size": 24,
    "max_batch_chars": 0,
    "context_before": 0,
    "context_after": 0,
    "scene_gap_seconds": 30.0,
    "max_retries": 2,
    "concurrency": 1,
    "context_strategy": "off",
}


def _migrate_legacy_quality_fallback(config: dict[str, Any]) -> dict[str, Any]:
    migrated = copy.deepcopy(config)
    llm = migrated.get("llm")
    if isinstance(llm, dict) and llm.get("fallback_chain") == LEGACY_AUTOMATIC_TRANSLATION_CHAIN:
        llm["fallback_chain"] = ["deepseek_flash"]
    translation = migrated.get("translation")
    if (
        isinstance(translation, dict)
        and translation.get("primary_profile") == "deepseek_flash"
        and translation.get("fallback_chain") == ["local_ct2_nllb"]
    ):
        translation["fallback_chain"] = []
    if (
        isinstance(translation, dict)
        and "scene_gap_seconds" not in translation
        and translation.get("primary_profile") == "deepseek_flash"
        and not translation.get("translation_profile")
        and all(
            translation.get(key) == value
            for key, value in LEGACY_AUTOMATIC_TRANSLATION_TUNING.items()
        )
    ):
        translation.update(CONSERVATIVE_TRANSLATION_TUNING)
    return migrated


def _deep_merge(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _is_deepseek_profile(profile: object) -> bool:
    if not isinstance(profile, dict):
        return False
    provider = str(profile.get("provider") or profile.get("api") or "").lower()
    base_url = str(profile.get("base_url") or "").lower()
    model = str(profile.get("model_id") or profile.get("model") or "").lower()
    return (
        provider in {"openai-compatible", "openai_compatible", "openai-completions"}
        and ("api.deepseek.com" in base_url or model.startswith("deepseek"))
    )


def _normalize_deepseek_profile(profile: object, fallback: dict[str, Any]) -> dict[str, Any]:
    normalized = copy.deepcopy(profile) if isinstance(profile, dict) else {}
    fallback_model = str(fallback.get("model_id") or "deepseek-v4-flash")
    model = str(normalized.get("model_id") or normalized.get("model") or "").strip()
    if not model.lower().startswith("deepseek"):
        model = fallback_model
    base_url = str(normalized.get("base_url") or "").strip()
    if not base_url.lower().startswith(("http://", "https://")):
        base_url = str(fallback.get("base_url") or "https://api.deepseek.com")
    normalized.pop("model", None)
    normalized.update(
        {
            "provider": "openai-completions",
            "api": "openai-completions",
            "model_id": model,
            "base_url": base_url,
        }
    )
    return normalized


def _migrate_existing_config(config: dict[str, Any], default: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    migrated = copy.deepcopy(config)
    changed = False
    workflow = migrated.get("workflow")
    raw_mode = workflow.get("mode") if isinstance(workflow, dict) else None
    if raw_mode not in WORKFLOW_MODES:
        # Advanced now performs multiple ASR passes and remote consensus work.
        # Legacy configs must opt in instead of silently inheriting the higher cost.
        migrated["workflow"] = {"mode": "basic"}
        changed = True

    llm = migrated.setdefault("llm", {})
    if not isinstance(llm, dict):
        llm = {}
        migrated["llm"] = llm
        changed = True
    profiles = llm.setdefault("profiles", {})
    if not isinstance(profiles, dict):
        profiles = {}
        llm["profiles"] = profiles
        changed = True
    fallback = default.get("llm", {}).get("profiles", {}).get(DEEPSEEK_PROFILE_ID, {})
    if DEEPSEEK_PROFILE_ID not in profiles:
        legacy = next((profile for profile in profiles.values() if _is_deepseek_profile(profile)), None)
        profiles[DEEPSEEK_PROFILE_ID] = copy.deepcopy(legacy if legacy is not None else fallback)
        changed = True
    canonical = _normalize_deepseek_profile(profiles[DEEPSEEK_PROFILE_ID], fallback)
    if profiles[DEEPSEEK_PROFILE_ID] != canonical:
        profiles[DEEPSEEK_PROFILE_ID] = canonical
        changed = True
    return migrated, changed


class ConfigManager:
    def __init__(self, paths: AppPaths):
        self.paths = paths
        self._lock = threading.RLock()
        self._config = self._load()

    @staticmethod
    def default_config() -> dict[str, Any]:
        default_path = Path(__file__).with_name("default_config.json")
        return json.loads(default_path.read_text(encoding="utf-8"))

    def _load(self) -> dict[str, Any]:
        default = self.default_config()
        if not self.paths.config_file.exists():
            return self._normalize_config(default, set(default.get("asr", {})))
        raw_text = self.paths.config_file.read_text(encoding="utf-8")
        parsed = json.loads(raw_text) if raw_text.strip() else {}
        if not isinstance(parsed, dict):
            raise ValueError("配置文件根节点必须是对象")
        user_config, migrated = _migrate_existing_config(parsed, default)
        user_config = _migrate_legacy_quality_fallback(user_config)
        if migrated:
            self._save_migrated_config(user_config)
        return self._normalize_config(
            _deep_merge(default, user_config),
            set(user_config.get("asr", {})) if isinstance(user_config.get("asr"), dict) else set(),
        )

    def _normalize_config(self, config: dict[str, Any], explicit_asr_keys: set[str] | None = None) -> dict[str, Any]:
        normalized = copy.deepcopy(config)
        default = self.default_config()
        llm = normalized.setdefault("llm", {})
        if not isinstance(llm, dict):
            llm = {}
            normalized["llm"] = llm
        profiles = llm.setdefault("profiles", {})
        if not isinstance(profiles, dict):
            profiles = {}
            llm["profiles"] = profiles
        fallback = default.get("llm", {}).get("profiles", {}).get(DEEPSEEK_PROFILE_ID, {})
        if not isinstance(profiles.get(DEEPSEEK_PROFILE_ID), dict):
            legacy = next((profile for profile in profiles.values() if _is_deepseek_profile(profile)), None)
            profiles[DEEPSEEK_PROFILE_ID] = copy.deepcopy(legacy if legacy is not None else fallback)
        profiles[DEEPSEEK_PROFILE_ID] = _normalize_deepseek_profile(
            profiles[DEEPSEEK_PROFILE_ID],
            fallback,
        )
        asr = normalized.setdefault("asr", {})
        # 旧配置只有 engine/model；启动时统一映射到正式 preset，并继续写回兼容字段供旧前端或脚本读取。
        explicit_asr_keys = explicit_asr_keys or set()
        preset_value = asr.get("preset") or asr.get("asr_preset")
        if "preset" not in explicit_asr_keys and "asr_preset" not in explicit_asr_keys and {"engine", "model"} & explicit_asr_keys:
            preset_value = None
        asr.update(
            asr_config_for_preset(
                preset_value,
                engine=asr.get("engine"),
                model=asr.get("model"),
            )
        )
        workflow = normalized.setdefault("workflow", {})
        workflow["mode"] = normalize_workflow_mode(workflow.get("mode"), default="basic")
        return normalized

    def _save_migrated_config(self, config: dict[str, Any]) -> None:
        try:
            self.paths.ensure_parent_dirs()
            tmp = self.paths.config_file.with_suffix(".json.migrate.tmp")
            tmp.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.paths.config_file)
        except OSError:
            try:
                tmp.unlink(missing_ok=True)
            except (OSError, UnboundLocalError):
                pass

    def reload(self) -> dict[str, Any]:
        with self._lock:
            self._config = self._load()
            return copy.deepcopy(self._config)

    def get(self) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._config)

    def update(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            workflow = patch.get("workflow")
            if isinstance(workflow, dict) and "mode" in workflow and workflow["mode"] not in WORKFLOW_MODES:
                raise ValueError("workflow.mode 必须是 basic 或 advanced")
            patch = _migrate_legacy_quality_fallback(patch)
            self._config = self._normalize_config(
                _deep_merge(self._config, patch),
                set(patch.get("asr", {})) if isinstance(patch.get("asr"), dict) else set(),
            )
            self._save_unlocked()
            return copy.deepcopy(self._config)

    def save(self) -> None:
        with self._lock:
            self._save_unlocked()

    def _save_unlocked(self) -> None:
        self.paths.ensure_parent_dirs()
        tmp = self.paths.config_file.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(self._config, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp.replace(self.paths.config_file)

    def model_dir(self) -> Path:
        value = self.get().get("paths", {}).get("model_dir")
        path = self.paths.resolve_runtime_path(value, "models")
        return path

    def cache_dir(self) -> Path:
        # 生产验证脚本需要隔离翻译缓存，避免历史 checkpoint 让“在线翻译”被误判为已执行。
        value = os.environ.get("VIDEOSUBTITLE_CACHE_DIR") or self.get().get("paths", {}).get("cache_dir")
        path = self.paths.resolve_runtime_path(value, "cache")
        path.mkdir(parents=True, exist_ok=True)
        return path

    def ffmpeg_path(self) -> str:
        return str(self.get().get("paths", {}).get("ffmpeg_path") or "ffmpeg")

    def ffprobe_path(self) -> str:
        ffmpeg = self.ffmpeg_path()
        if ffmpeg.lower().endswith("ffmpeg.exe"):
            return ffmpeg[:-10] + "ffprobe.exe"
        if ffmpeg.lower().endswith("ffmpeg"):
            return ffmpeg[:-6] + "ffprobe"
        return "ffprobe"

    def llm_profiles(self) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._config.setdefault("llm", {}).setdefault("profiles", {}))

    def fallback_chain(self) -> list[str]:
        with self._lock:
            return list(self._config.setdefault("llm", {}).setdefault("fallback_chain", []))

    def set_fallback_chain(self, chain: list[str]) -> dict[str, Any]:
        with self._lock:
            self._config.setdefault("llm", {})["fallback_chain"] = list(chain)
            self._save_unlocked()
            return copy.deepcopy(self._config)

    def upsert_profile(self, name: str, profile: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._config.setdefault("llm", {}).setdefault("profiles", {})[name] = copy.deepcopy(profile)
            self._config = self._normalize_config(self._config)
            self._save_unlocked()
            return copy.deepcopy(self._config)

    def delete_profile(self, name: str) -> bool:
        with self._lock:
            if name == DEEPSEEK_PROFILE_ID:
                return False
            profiles = self._config.setdefault("llm", {}).setdefault("profiles", {})
            existed = name in profiles
            profiles.pop(name, None)
            chain = [item for item in self._config.setdefault("llm", {}).setdefault("fallback_chain", []) if item != name]
            self._config.setdefault("llm", {})["fallback_chain"] = chain
            self._save_unlocked()
            return existed

    def asr_models(self) -> dict[str, Any]:
        model_dir = self.model_dir()
        return {
            "model_dir": str(model_dir),
            "presets": [
                {
                    "name": status.name,
                    "label": status.details.get("label", status.name),
                    "provider": status.provider,
                    "model": status.details.get("model_name", ""),
                    "available": status.available,
                    "missing_files": status.missing_files,
                    "description": status.details.get("description", ""),
                }
                for status in (check_asr_preset_asset(model_dir, name) for name in ASR_PRESET_ORDER)
            ],
        }
