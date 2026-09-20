from __future__ import annotations

import copy
import json
import os
import shutil
import threading
from pathlib import Path
import re
from typing import Any

from video_subtitle.infra.model_assets import ASR_PRESET_ORDER, asr_config_for_preset, check_asr_preset_asset
from video_subtitle.infra.remote_transport import RemoteTransportConfig, RemoteTransportError, validated_base_url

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
REMOTE_PROVIDERS = {"openai-compatible", "openai_compatible", "openai-completions"}
ENV_NAME_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
REMOTE_LONG_DOCUMENT_DEFAULTS = {
    "max_cues_per_request": 80,
    "max_request_chars": 48_000,
    "max_output_tokens": 8_192,
}


def _bounded_int(value: Any, default: int, minimum: int, maximum: int) -> int:
    try:
        result = int(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, result))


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
        provider in REMOTE_PROVIDERS
        and ("api.deepseek.com" in base_url or model.startswith("deepseek"))
    )


def _normalize_deepseek_profile(profile: object, fallback: dict[str, Any]) -> dict[str, Any]:
    normalized = copy.deepcopy(profile) if isinstance(profile, dict) else {}
    fallback_model = str(fallback.get("model_id") or "deepseek-v4.1-flash-expires-on-0910")
    model = str(normalized.get("model_id") or normalized.get("model") or "").strip()
    if not model:
        model = fallback_model
    base_url = str(normalized.get("base_url") or "").strip()
    if not base_url:
        base_url = str(fallback.get("base_url") or "https://api.deepseek.com")
    normalized.pop("model", None)
    normalized.update(
        {
            "provider": "openai-completions",
            "api": "openai-completions",
            "model_id": model,
            "base_url": base_url,
            "auth_mode": str(normalized.get("auth_mode") or "bearer"),
            "api_key_env": str(normalized.get("api_key_env") or "").strip(),
            "allow_insecure_http": bool(normalized.get("allow_insecure_http", False)),
            "request_retries": _bounded_int(normalized.get("request_retries"), 2, 0, 5),
        }
    )
    return normalized


def _normalize_remote_long_document_limits(profile: dict[str, Any]) -> dict[str, Any]:
    normalized = copy.deepcopy(profile)
    normalized["max_cues_per_request"] = _bounded_int(
        profile.get("max_cues_per_request"), REMOTE_LONG_DOCUMENT_DEFAULTS["max_cues_per_request"], 1, 500
    )
    normalized["max_request_chars"] = _bounded_int(
        profile.get("max_request_chars"), REMOTE_LONG_DOCUMENT_DEFAULTS["max_request_chars"], 4_096, 500_000
    )
    normalized["max_output_tokens"] = _bounded_int(
        profile.get("max_output_tokens"), REMOTE_LONG_DOCUMENT_DEFAULTS["max_output_tokens"], 512, 262_144
    )
    return normalized


def _migrate_existing_config(config: dict[str, Any], default: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    migrated = copy.deepcopy(config)
    changed = False
    if migrated.get("config_version") != 2:
        migrated["config_version"] = 2
        changed = True
    workflow = migrated.get("workflow")
    raw_mode = workflow.get("mode") if isinstance(workflow, dict) else None
    if raw_mode != "single_track":
        migrated["workflow"] = {"mode": "single_track"}
        changed = True
    pipeline = migrated.get("json_pipeline")
    if not isinstance(pipeline, dict):
        pipeline = {}
        migrated["json_pipeline"] = pipeline
    if pipeline.get("mode") != "single_track" or pipeline.get("correction_enabled") is not True or "tracks" in pipeline:
        pipeline.update(mode="single_track", correction_enabled=True)
        pipeline.pop("tracks", None)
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
    for name, profile in list(profiles.items()):
        if not isinstance(profile, dict):
            continue
        provider = str(profile.get("provider") or profile.get("api") or "").lower()
        if provider not in REMOTE_PROVIDERS:
            continue
        canonical_profile = _normalize_remote_long_document_limits(profile)
        if profile != canonical_profile:
            profiles[name] = canonical_profile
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
        normalized = self._normalize_config(
            _deep_merge(default, user_config),
            set(user_config.get("asr", {})) if isinstance(user_config.get("asr"), dict) else set(),
        )
        self._validate_config(normalized)
        if migrated:
            self._save_migrated_config(normalized)
        return normalized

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
        for name, profile in list(profiles.items()):
            if not isinstance(profile, dict):
                continue
            provider = str(profile.get("provider") or profile.get("api") or "").lower()
            if provider not in REMOTE_PROVIDERS:
                continue
            normalized_profile = copy.deepcopy(profile)
            normalized_profile.update(
                {
                    "provider": "openai-completions",
                    "api": "openai-completions",
                    "model_id": str(profile.get("model_id") or profile.get("model") or "").strip(),
                    "base_url": str(profile.get("base_url") or "").strip().rstrip("/"),
                    "auth_mode": str(profile.get("auth_mode") or "bearer"),
                    "api_key_env": str(profile.get("api_key_env") or "").strip(),
                    "allow_insecure_http": bool(profile.get("allow_insecure_http", False)),
                    "request_retries": _bounded_int(profile.get("request_retries"), 2, 0, 5),
                }
            )
            normalized_profile = _normalize_remote_long_document_limits(normalized_profile)
            if "model_name" in profile:
                normalized_profile["model_name"] = str(profile.get("model_name") or "").strip()
            normalized_profile.pop("model", None)
            profiles[name] = normalized_profile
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
        pipeline = normalized.setdefault("json_pipeline", {})
        pipeline.pop("tracks", None)
        pipeline.update(mode="single_track", correction_enabled=True)
        return normalized

    @staticmethod
    def _validate_remote_profiles(config: dict[str, Any]) -> None:
        profiles = config.get("llm", {}).get("profiles", {})
        if not isinstance(profiles, dict):
            raise ValueError("llm.profiles 必须是对象")
        for name, profile in profiles.items():
            if not isinstance(profile, dict):
                raise ValueError(f"Profile {name} 必须是对象")
            provider = str(profile.get("provider") or profile.get("api") or "").lower()
            if provider not in REMOTE_PROVIDERS:
                continue
            model = str(profile.get("model_id") or profile.get("model") or "").strip()
            if not model:
                raise ValueError(f"Profile {name} 缺少模型 ID")
            auth_mode = str(profile.get("auth_mode") or "bearer")
            if auth_mode not in {"bearer", "none"}:
                raise ValueError(f"Profile {name} 的鉴权方式无效")
            if not isinstance(profile.get("system_prompt", ""), str) or len(profile.get("system_prompt", "")) > 8000:
                raise ValueError(f"Profile {name} 的服务补充指令不能超过 8000 字符")
            env_name = str(profile.get("api_key_env") or "").strip()
            if env_name and ENV_NAME_PATTERN.fullmatch(env_name) is None:
                raise ValueError(f"Profile {name} 的 API Key 环境变量名无效")
            try:
                timeout = float(profile.get("timeout", config.get("llm", {}).get("timeout", 60)))
                request_retries = int(profile.get("request_retries", 2))
                max_cues = int(profile.get("max_cues_per_request", REMOTE_LONG_DOCUMENT_DEFAULTS["max_cues_per_request"]))
                max_chars = int(profile.get("max_request_chars", REMOTE_LONG_DOCUMENT_DEFAULTS["max_request_chars"]))
                max_output_tokens = int(profile.get("max_output_tokens", REMOTE_LONG_DOCUMENT_DEFAULTS["max_output_tokens"]))
            except (TypeError, ValueError):
                raise ValueError(f"Profile {name} 的超时或重试配置无效") from None
            if not 5 <= timeout <= 600 or not 0 <= request_retries <= 5:
                raise ValueError(f"Profile {name} 的超时或重试配置超出范围")
            if not (1 <= max_cues <= 500 and 4_096 <= max_chars <= 500_000 and 512 <= max_output_tokens <= 262_144):
                raise ValueError(f"Profile {name} 的长文请求配置超出范围")
            try:
                validated_base_url(
                    RemoteTransportConfig(
                        base_url=str(profile.get("base_url") or ""),
                        auth_mode=auth_mode,
                        allow_insecure_http=bool(profile.get("allow_insecure_http", False)),
                        timeout=timeout,
                        request_retries=request_retries,
                    )
                )
            except RemoteTransportError as exc:
                raise ValueError(f"Profile {name}: {exc}") from None

    @staticmethod
    def _validate_completion_chain(config: dict[str, Any]) -> None:
        llm = config.get("llm", {})
        profiles = llm.get("profiles", {}) if isinstance(llm, dict) else {}
        chain = llm.get("fallback_chain", []) if isinstance(llm, dict) else []
        if not isinstance(profiles, dict):
            raise ValueError("llm.profiles 必须是对象")
        if not isinstance(chain, list):
            raise ValueError("llm.fallback_chain 必须是数组")
        normalized_chain = [str(item) for item in chain]
        if len(normalized_chain) != len(set(normalized_chain)):
            raise ValueError("翻译链路不能包含重复 Profile")
        unknown = [name for name in normalized_chain if name not in profiles]
        if unknown:
            raise ValueError(f"未知 Profile: {', '.join(unknown)}")
        unsupported = [
            name
            for name in normalized_chain
            if str(profiles[name].get("provider") or profiles[name].get("api") or "").lower()
            not in REMOTE_PROVIDERS
        ]
        if unsupported:
            raise ValueError(
                "当前统一 JSON 翻译链路不支持这些 Profile: " + ", ".join(unsupported)
            )

    @classmethod
    def _validate_config(cls, config: dict[str, Any]) -> None:
        quality = config.get("translation", {}) or {}
        context = quality.get("context_cues", 4)
        if isinstance(context, bool) or not isinstance(context, int) or not 0 <= context <= 20:
            raise ValueError("上下文字幕条数必须是 0 到 20 的整数")
        auto_refine = quality.get("auto_refine_enabled", True)
        refine_rounds = quality.get("auto_refine_max_rounds", 2)
        refine_units = quality.get("auto_refine_max_units", 48)
        if not isinstance(auto_refine, bool):
            raise ValueError("自动打磨开关必须是布尔值")
        if isinstance(refine_rounds, bool) or not isinstance(refine_rounds, int) or not 0 <= refine_rounds <= 4:
            raise ValueError("自动打磨轮数必须是 0 到 4 的整数")
        if isinstance(refine_units, bool) or not isinstance(refine_units, int) or not 1 <= refine_units <= 200:
            raise ValueError("自动打磨候选数必须是 1 到 200 的整数")
        instructions = quality.get("instructions", "")
        glossary = quality.get("glossary", {})
        if not isinstance(instructions, str) or len(instructions) > 8000:
            raise ValueError("翻译要求不能超过 8000 字符")
        if not isinstance(glossary, dict) or len(glossary) > 200 or any(
            not isinstance(k, str) or not k.strip() or not isinstance(v, str) or not v.strip()
            or len(k) > 200 or len(v) > 500 for k, v in glossary.items()
        ):
            raise ValueError("术语表最多 200 项，每项必须提供原文和译文")
        cls._validate_remote_profiles(config)
        cls._validate_completion_chain(config)

    def _save_migrated_config(self, config: dict[str, Any]) -> None:
        tmp = self.paths.config_file.with_suffix(".json.migrate.tmp")
        try:
            self.paths.ensure_parent_dirs()
            backup = self.paths.config_file.with_suffix(".pre-v2.bak")
            if self.paths.config_file.exists() and not backup.exists():
                shutil.copy2(self.paths.config_file, backup)
            tmp.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.paths.config_file)
        finally:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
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
                raise ValueError("workflow.mode 必须是 single_track（兼容 basic / advanced）")
            patch = _migrate_legacy_quality_fallback(patch)
            merged = _deep_merge(self._config, patch)
            if isinstance(patch.get("translation"), dict) and "glossary" in patch["translation"]:
                merged["translation"]["glossary"] = copy.deepcopy(patch["translation"]["glossary"])
            self._validate_config(merged)
            candidate = self._normalize_config(
                merged,
                set(patch.get("asr", {})) if isinstance(patch.get("asr"), dict) else set(),
            )
            self._validate_config(candidate)
            self._write_unlocked(candidate)
            self._config = candidate
            return copy.deepcopy(self._config)

    def save(self) -> None:
        with self._lock:
            self._save_unlocked()

    def _save_unlocked(self) -> None:
        self._write_unlocked(self._config)

    def _write_unlocked(self, config: dict[str, Any]) -> None:
        self.paths.ensure_parent_dirs()
        tmp = self.paths.config_file.with_suffix(".json.tmp")
        try:
            tmp.write_text(
                json.dumps(config, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            tmp.replace(self.paths.config_file)
        finally:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass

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
            candidate = copy.deepcopy(self._config)
            candidate.setdefault("llm", {})["fallback_chain"] = list(chain)
            self._sync_translation_chain(candidate, list(chain))
            self._validate_config(candidate)
            self._write_unlocked(candidate)
            self._config = candidate
            return copy.deepcopy(self._config)

    @staticmethod
    def _sync_translation_chain(candidate: dict[str, Any], chain: list[str]) -> None:
        translation = candidate.setdefault("translation", {})
        translation["primary_profile"] = chain[0] if chain else ""
        translation["fallback_chain"] = list(chain[1:])
        if "translation_profile" in translation:
            translation["translation_profile"] = chain[0] if chain else ""

    def upsert_translation_service(
        self,
        name: str,
        profile: dict[str, Any],
        make_primary: bool = False,
    ) -> dict[str, Any]:
        """Persist a service and its routing change as one locked transaction."""

        normalized_name = str(name).strip()
        if not normalized_name:
            raise ValueError("服务名称不能为空")
        with self._lock:
            candidate = copy.deepcopy(self._config)
            profiles = candidate.setdefault("llm", {}).setdefault("profiles", {})
            existing = profiles.get(normalized_name, {})
            profiles[normalized_name] = _deep_merge(existing, copy.deepcopy(profile))
            if make_primary:
                prior_chain = candidate.setdefault("llm", {}).setdefault("fallback_chain", [])
                chain = [normalized_name, *[item for item in prior_chain if item != normalized_name]]
                candidate["llm"]["fallback_chain"] = chain
                self._sync_translation_chain(candidate, chain)
            self._validate_config(candidate)
            candidate = self._normalize_config(candidate)
            self._validate_config(candidate)
            self._write_unlocked(candidate)
            self._config = candidate
            return copy.deepcopy(self._config)

    def upsert_profile(self, name: str, profile: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            candidate = copy.deepcopy(self._config)
            candidate.setdefault("llm", {}).setdefault("profiles", {})[name] = copy.deepcopy(profile)
            raw_provider = str(profile.get("provider") or profile.get("api") or "").lower()
            if name != DEEPSEEK_PROFILE_ID or raw_provider in REMOTE_PROVIDERS:
                self._validate_config(candidate)
            candidate = self._normalize_config(candidate)
            self._validate_config(candidate)
            self._write_unlocked(candidate)
            self._config = candidate
            return copy.deepcopy(self._config)

    def delete_profile(self, name: str) -> bool:
        with self._lock:
            if name == DEEPSEEK_PROFILE_ID:
                return False
            candidate = copy.deepcopy(self._config)
            profiles = candidate.setdefault("llm", {}).setdefault("profiles", {})
            existed = name in profiles
            if not existed:
                return False
            profiles.pop(name, None)
            current_chain = candidate.setdefault("llm", {}).setdefault("fallback_chain", [])
            was_in_chain = name in current_chain
            chain = [item for item in current_chain if item != name]
            if was_in_chain and not chain:
                chain = [DEEPSEEK_PROFILE_ID]
            candidate.setdefault("llm", {})["fallback_chain"] = chain
            self._sync_translation_chain(candidate, chain)
            self._validate_config(candidate)
            self._write_unlocked(candidate)
            self._config = candidate
            return True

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
