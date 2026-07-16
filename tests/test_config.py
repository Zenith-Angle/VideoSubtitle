from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json

from video_subtitle.config.manager import ConfigManager
from video_subtitle.config.paths import AppPaths


def test_default_config_uses_project_models(config_manager: ConfigManager) -> None:
    cfg = config_manager.get()
    assert cfg["paths"]["model_dir"] == "models"
    assert config_manager.model_dir() == config_manager.paths.app_root / "models"
    assert cfg["asr"]["preset"] == "large-v3-turbo"
    assert cfg["asr"]["model"] == "large-v3-turbo"
    assert cfg["llm"]["fallback_chain"] == ["deepseek_flash"]
    assert set(cfg["llm"]["profiles"]) == {"deepseek_flash", "local_ct2_nllb"}
    assert cfg["llm"]["profiles"]["deepseek_flash"]["provider"] == "openai-completions"
    assert cfg["llm"]["profiles"]["deepseek_flash"]["api"] == "openai-completions"
    assert cfg["llm"]["profiles"]["deepseek_flash"]["thinking"] == "disabled"
    assert cfg["translation"]["enabled"] is True
    assert cfg["translation"]["segmentation_mode"] == "conservative"
    planning = cfg["translation"]["subtitle_planning"]
    assert planning["enabled"] is False
    assert planning["preprocess_enabled"] is False
    assert planning["postprocess_enabled"] is False
    assert planning["predictive_completion"] is False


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
