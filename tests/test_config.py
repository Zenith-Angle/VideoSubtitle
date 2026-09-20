from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import pytest

from video_subtitle.config.manager import ConfigManager
from video_subtitle.config.paths import AppPaths


def test_default_config_uses_project_models(config_manager: ConfigManager) -> None:
    cfg = config_manager.get()
    assert cfg["paths"]["model_dir"] == "models"
    assert config_manager.model_dir() == config_manager.paths.app_root / "models"
    assert cfg["asr"]["preset"] == "large-v3"
    assert cfg["asr"]["engine"] == "faster-whisper"
    assert cfg["asr"]["model"] == "large-v3"
    assert cfg["asr"]["language"] == "auto"
    assert cfg["workflow"]["mode"] == "single_track"
    assert cfg["llm"]["fallback_chain"] == ["deepseek_flash"]
    assert set(cfg["llm"]["profiles"]) == {"deepseek_flash", "local_ct2_nllb"}
    assert cfg["llm"]["profiles"]["deepseek_flash"]["provider"] == "openai-completions"
    assert cfg["llm"]["profiles"]["deepseek_flash"]["api"] == "openai-completions"
    assert cfg["llm"]["profiles"]["deepseek_flash"]["thinking"] == "disabled"
    assert cfg["translation"]["enabled"] is True
    assert cfg["translation"]["segmentation_mode"] == "basic"
    assert cfg["translation"]["style"] == "natural_subtitle"
    assert cfg["translation"]["batch_size"] == 24
    assert cfg["translation"]["context_before"] == 0
    assert cfg["translation"]["context_after"] == 0
    assert cfg["translation"]["context_strategy"] == "off"
    assert cfg["translation"]["scene_gap_seconds"] == 30.0
    assert cfg["translation"]["auto_refine_enabled"] is True
    assert cfg["translation"]["auto_refine_max_rounds"] == 2
    assert cfg["translation"]["auto_refine_max_units"] == 48
    planning = cfg["translation"]["subtitle_planning"]
    assert planning["enabled"] is False
    assert planning["preprocess_enabled"] is False
    assert planning["postprocess_enabled"] is False
    assert planning["predictive_completion"] is False


@pytest.mark.parametrize("patch", [
    {"auto_refine_enabled": "yes"},
    {"auto_refine_max_rounds": True},
    {"auto_refine_max_rounds": 5},
    {"auto_refine_max_units": 0},
    {"auto_refine_max_units": 201},
])
def test_auto_refine_limits_are_validated(config_manager: ConfigManager, patch: dict) -> None:
    with pytest.raises(ValueError, match="自动打磨"):
        config_manager.update({"translation": patch})


def test_concurrent_config_updates_do_not_lose_independent_keys(config_manager: ConfigManager) -> None:
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda index: config_manager.update({"concurrency_test": {f"key_{index}": index}}), range(16)))

    assert config_manager.get()["concurrency_test"] == {f"key_{index}": index for index in range(16)}


def test_update_and_profile_management(config_manager: ConfigManager) -> None:
    config_manager.update({"paths": {"model_dir": "models"}})
    assert config_manager.model_dir().name == "models"
    config_manager.upsert_profile(
        "demo",
        {
            "provider": "openai_compatible",
            "model_id": "deepseek-v4-flash",
            "api_key": "",
            "base_url": "https://api.deepseek.com",
        },
    )
    assert "demo" in config_manager.llm_profiles()
    config_manager.set_fallback_chain(["demo"])
    assert config_manager.fallback_chain() == ["demo"]
    assert config_manager.delete_profile("demo") is True


def test_deleting_only_custom_primary_falls_back_to_builtin(config_manager: ConfigManager) -> None:
    config_manager.upsert_profile(
        "custom",
        {
            "provider": "openai-completions",
            "model_id": "custom-model",
            "base_url": "https://gateway.example.test/v1",
            "auth_mode": "none",
        },
    )
    config_manager.set_fallback_chain(["custom"])

    assert config_manager.get()["translation"]["primary_profile"] == "custom"
    assert config_manager.delete_profile("custom") is True

    cfg = config_manager.get()
    assert cfg["llm"]["fallback_chain"] == ["deepseek_flash"]
    assert cfg["translation"]["primary_profile"] == "deepseek_flash"
    assert cfg["translation"]["fallback_chain"] == []


def test_deepseek_profile_keeps_protocol_but_allows_custom_model(config_manager: ConfigManager) -> None:
    config_manager.upsert_profile(
        "deepseek_flash",
        {
            "provider": "local_ct2",
            "api": "local_ct2",
            "model": "nllb-200-distilled-600m-ct2",
            "api_key": "test-key",
            "base_url": "",
        },
    )

    profile = config_manager.llm_profiles()["deepseek_flash"]
    assert profile["provider"] == "openai-completions"
    assert profile["api"] == "openai-completions"
    assert profile["model_id"] == "nllb-200-distilled-600m-ct2"
    assert profile["base_url"] == "https://api.deepseek.com"
    assert profile["api_key"] == "test-key"
    assert "model" not in profile


def test_old_asr_engine_model_config_maps_to_preset(config_manager: ConfigManager) -> None:
    cfg = config_manager.update({"asr": {"engine": "whisperx", "model": "large-v3-turbo"}})

    assert cfg["asr"]["preset"] == "whisperx-silero-optimized"
    assert cfg["asr"]["engine"] == "whisperx"
    assert cfg["asr"]["model"] == "large-v3-turbo"


def test_legacy_default_nllb_fallback_is_removed_on_load(tmp_path) -> None:
    config_file = tmp_path / "config.json"
    config_file.write_text(
        json.dumps(
            {
                "llm": {"fallback_chain": ["deepseek_flash", "local_ct2_nllb"]},
                "translation": {
                    "primary_profile": "deepseek_flash",
                    "fallback_chain": ["local_ct2_nllb"],
                },
            }
        ),
        encoding="utf-8",
    )

    cfg = ConfigManager(AppPaths(app_root=tmp_path, config_file=config_file)).get()

    assert cfg["llm"]["fallback_chain"] == ["deepseek_flash"]
    assert cfg["translation"]["fallback_chain"] == []
    assert cfg["workflow"]["mode"] == "single_track"


def test_existing_empty_config_migrates_to_basic_and_persists(tmp_path) -> None:
    config_file = tmp_path / "config.json"
    config_file.write_text("", encoding="utf-8")

    cfg = ConfigManager(AppPaths(app_root=tmp_path, config_file=config_file)).get()

    assert cfg["workflow"]["mode"] == "single_track"
    assert json.loads(config_file.read_text(encoding="utf-8"))["workflow"]["mode"] == "single_track"


def test_update_without_workflow_keeps_current_mode(config_manager) -> None:
    config_manager.update({"workflow": {"mode": "advanced"}})

    cfg = config_manager.update({"translation": {"target_language": "zh"}})

    assert cfg["workflow"]["mode"] == "single_track"


def test_update_rejects_invalid_workflow_mode(config_manager) -> None:
    with pytest.raises(ValueError, match="single_track"):
        config_manager.update({"workflow": {"mode": "experimental"}})


def test_invalid_remote_profile_does_not_mutate_config(config_manager: ConfigManager) -> None:
    before = config_manager.get()

    with pytest.raises(ValueError, match="HTTPS"):
        config_manager.upsert_profile(
            "remote",
            {
                "provider": "openai-completions",
                "model_id": "model",
                "base_url": "http://api.example.test/v1",
                "auth_mode": "none",
            },
        )

    assert config_manager.get() == before


def test_translation_service_upsert_is_atomic_and_promotes_without_losing_chain(config_manager, monkeypatch) -> None:
    config_manager.upsert_translation_service(
        "first",
        {
            "provider": "openai-completions",
            "model_id": "first-model",
            "model_name": "First model",
            "base_url": "https://first.example.test/v1",
            "auth_mode": "none",
        },
        make_primary=True,
    )
    assert config_manager.fallback_chain() == ["first", "deepseek_flash"]
    before = config_manager.get()

    monkeypatch.setattr(config_manager, "_write_unlocked", lambda candidate: (_ for _ in ()).throw(OSError("disk failed")))
    with pytest.raises(OSError, match="disk failed"):
        config_manager.upsert_translation_service(
            "second",
            {
                "provider": "openai-completions",
                "model_id": "second-model",
                "base_url": "https://second.example.test/v1",
                "auth_mode": "none",
            },
            make_primary=True,
        )
    assert config_manager.get() == before


@pytest.mark.parametrize("config_version", [1, 2])
def test_invalid_remote_profile_on_disk_fails_closed(tmp_path, config_version) -> None:
    config_file = tmp_path / "config.json"
    config_file.write_text(
        json.dumps(
            {
                "config_version": config_version,
                "llm": {
                    "profiles": {
                        "deepseek_flash": {
                            "provider": "openai-completions",
                            "model_id": "model",
                            "base_url": "https://user:secret@example.test/v1",
                        }
                    },
                    "fallback_chain": ["deepseek_flash"],
                },
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="远端地址无效"):
        ConfigManager(AppPaths(app_root=tmp_path, config_file=config_file))


def test_failed_config_write_keeps_memory_and_disk_unchanged(config_manager: ConfigManager, monkeypatch) -> None:
    config_manager.save()
    before = config_manager.get()
    persisted_before = config_manager.paths.config_file.read_bytes()

    def fail_write(_candidate):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(config_manager, "_write_unlocked", fail_write)

    with pytest.raises(OSError, match="simulated"):
        config_manager.update({"translation": {"target_language": "en"}})

    assert config_manager.get() == before
    assert config_manager.paths.config_file.read_bytes() == persisted_before


def test_config_rejects_invalid_retry_before_normalization(config_manager: ConfigManager) -> None:
    before = config_manager.get()

    with pytest.raises(ValueError, match="超时或重试配置无效"):
        config_manager.update(
            {"llm": {"profiles": {"deepseek_flash": {"request_retries": "invalid"}}}}
        )

    assert config_manager.get() == before


def test_v1_remote_profile_golden_migrates_with_backup(tmp_path) -> None:
    fixture = Path(__file__).parent / "fixtures" / "config" / "legacy_remote_profile_v1.json"
    config_file = tmp_path / "config.json"
    original = fixture.read_text(encoding="utf-8")
    config_file.write_text(original, encoding="utf-8")

    cfg = ConfigManager(AppPaths(app_root=tmp_path, config_file=config_file)).get()

    profile = cfg["llm"]["profiles"]["legacy_remote"]
    assert cfg["config_version"] == 2
    assert profile["provider"] == "openai-completions"
    assert profile["base_url"] == "https://gateway.example.test/vendor/v1"
    assert profile["api_key"] == "legacy-placeholder-secret"
    assert profile["auth_mode"] == "bearer"
    assert profile["request_retries"] == 2
    assert profile["max_cues_per_request"] == 80
    assert profile["max_request_chars"] == 48_000
    assert profile["max_output_tokens"] == 8_192
    persisted = json.loads(config_file.read_text(encoding="utf-8"))
    assert persisted["llm"]["profiles"]["legacy_remote"]["provider"] == "openai-completions"
    assert persisted["llm"]["profiles"]["legacy_remote"]["request_retries"] == 2
    assert persisted["llm"]["profiles"]["legacy_remote"]["max_cues_per_request"] == 80
    assert config_file.with_suffix(".pre-v2.bak").read_text(encoding="utf-8") == original


def test_renamed_deepseek_profile_is_copied_without_losing_credentials(tmp_path) -> None:
    config_file = tmp_path / "config.json"
    config_file.write_text(
        json.dumps(
            {
                "workflow": {"mode": "advanced"},
                "llm": {
                    "profiles": {
                        "my_deepseek": {
                            "provider": "openai-completions",
                            "model_id": "deepseek-custom",
                            "api_key": "test-placeholder-key",
                            "base_url": "https://api.deepseek.com",
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    cfg = ConfigManager(AppPaths(app_root=tmp_path, config_file=config_file)).get()

    copied = cfg["llm"]["profiles"]["deepseek_flash"]
    assert copied["api_key"] == "test-placeholder-key"
    assert copied["base_url"] == "https://api.deepseek.com"
    assert copied["model_id"] == "deepseek-custom"
    assert copied["provider"] == "openai-completions"


def test_existing_config_without_deepseek_profile_gets_blank_default(tmp_path) -> None:
    config_file = tmp_path / "config.json"
    config_file.write_text(
        json.dumps({"llm": {"profiles": {"local": {"provider": "local_ct2", "model_id": "local"}}}}),
        encoding="utf-8",
    )

    cfg = ConfigManager(AppPaths(app_root=tmp_path, config_file=config_file)).get()

    assert cfg["llm"]["profiles"]["deepseek_flash"]["api_key"] == ""
    assert cfg["llm"]["profiles"]["local"]["model_id"] == "local"


def test_remote_profile_rejects_invalid_long_document_limits(config_manager: ConfigManager) -> None:
    before = config_manager.get()

    with pytest.raises(ValueError, match="长文请求配置超出范围"):
        config_manager.upsert_profile(
            "remote",
            {
                "provider": "openai-completions",
                "model_id": "model",
                "base_url": "https://api.example.test/v1",
                "auth_mode": "none",
                "max_cues_per_request": 0,
                "max_request_chars": 1_000,
                "max_output_tokens": 100,
            },
        )

    assert config_manager.get() == before


def test_legacy_automatic_translation_tuning_is_migrated(tmp_path) -> None:
    config_file = tmp_path / "config.json"
    config_file.write_text(
        json.dumps(
            {
                "translation": {
                    "primary_profile": "deepseek_flash",
                    "style": "natural_subtitle",
                    "batch_size": 512,
                    "max_batch_chars": 0,
                    "context_before": 24,
                    "context_after": 6,
                    "max_retries": 3,
                    "concurrency": 1,
                    "context_strategy": "partial",
                }
            }
        ),
        encoding="utf-8",
    )

    cfg = ConfigManager(AppPaths(app_root=tmp_path, config_file=config_file)).get()
    translation = cfg["translation"]

    assert translation["style"] == "faithful"
    assert translation["batch_size"] == 24
    assert translation["context_before"] == 0
    assert translation["context_after"] == 0
    assert translation["max_retries"] == 2
    assert translation["context_strategy"] == "off"
    assert translation["scene_gap_seconds"] == 30.0


def test_custom_translation_tuning_is_not_migrated(tmp_path) -> None:
    config_file = tmp_path / "config.json"
    config_file.write_text(
        json.dumps(
            {
                "translation": {
                    "style": "natural_subtitle",
                    "batch_size": 64,
                    "max_batch_chars": 0,
                    "context_before": 24,
                    "context_after": 6,
                    "max_retries": 3,
                    "concurrency": 1,
                    "context_strategy": "partial",
                }
            }
        ),
        encoding="utf-8",
    )

    translation = ConfigManager(
        AppPaths(app_root=tmp_path, config_file=config_file)
    ).get()["translation"]

    assert translation["batch_size"] == 64
    assert translation["style"] == "natural_subtitle"
    assert translation["context_strategy"] == "partial"


def test_legacy_tuning_for_custom_profile_is_not_migrated(tmp_path) -> None:
    config_file = tmp_path / "config.json"
    legacy = {
        "style": "natural_subtitle",
        "batch_size": 512,
        "max_batch_chars": 0,
        "context_before": 24,
        "context_after": 6,
        "max_retries": 3,
        "concurrency": 1,
        "context_strategy": "partial",
        "primary_profile": "custom_local",
    }
    config_file.write_text(json.dumps({"translation": legacy}), encoding="utf-8")

    translation = ConfigManager(
        AppPaths(app_root=tmp_path, config_file=config_file)
    ).get()["translation"]

    assert translation["batch_size"] == 512
    assert translation["primary_profile"] == "custom_local"
    assert translation["batch_size"] == 512
    assert translation["context_before"] == 24


def test_update_applies_same_legacy_tuning_migration_as_disk_load(config_manager) -> None:
    cfg = config_manager.update(
        {
            "translation": {
                "style": "natural_subtitle",
                "batch_size": 512,
                "max_batch_chars": 0,
                "context_before": 24,
                "context_after": 6,
                "max_retries": 3,
                "concurrency": 1,
                "context_strategy": "partial",
                "primary_profile": "deepseek_flash",
            }
        }
    )

    assert cfg["translation"]["style"] == "faithful"
    assert cfg["translation"]["batch_size"] == 24
    assert cfg["translation"]["scene_gap_seconds"] == 30.0


@pytest.mark.parametrize("mode", ["basic", "advanced", "single_track"])
def test_legacy_pipeline_settings_normalize_to_one_workflow(config_manager, mode):
    saved = config_manager.update({"workflow": {"mode": mode}, "json_pipeline": {"mode": mode, "correction_enabled": False, "tracks": ["old"]}})
    assert saved["workflow"]["mode"] == saved["json_pipeline"]["mode"] == "single_track"
    assert saved["json_pipeline"]["correction_enabled"] is True
    assert "tracks" not in saved["json_pipeline"]
    legacy = dict(saved)
    legacy["workflow"] = {"mode": mode}
    legacy["json_pipeline"] = {"mode": "basic", "correction_enabled": False, "tracks": ["old"]}
    config_manager.paths.config_file.write_text(json.dumps(legacy), encoding="utf-8")
    config_manager.reload()
    persisted = json.loads(config_manager.paths.config_file.read_text(encoding="utf-8"))
    assert persisted["workflow"]["mode"] == persisted["json_pipeline"]["mode"] == "single_track"
    assert persisted["llm"]["profiles"] == saved["llm"]["profiles"]
    assert "tracks" not in persisted["json_pipeline"]
