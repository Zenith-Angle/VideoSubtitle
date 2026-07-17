from __future__ import annotations

from video_subtitle.config.workflows import workflow_config_patch, workflow_translation_settings


def test_basic_workflow_is_simple_natural_deepseek_pipeline() -> None:
    patch = workflow_config_patch("basic")
    translation = patch["translation"]

    assert patch["workflow"]["mode"] == "basic"
    assert patch["llm"]["fallback_chain"] == ["deepseek_flash"]
    assert translation["translation_profile"] == "deepseek_flash"
    assert translation["segmentation_mode"] == "basic"
    assert translation["style"] == "natural_subtitle"
    assert translation["subtitle_planning"]["enabled"] is False


def test_advanced_workflow_matches_frozen_research_settings() -> None:
    translation = workflow_translation_settings("advanced")

    assert translation["segmentation_mode"] == "conservative"
    assert translation["style"] == "faithful"
    assert translation["batch_size"] == 24
    assert translation["scene_gap_seconds"] == 30.0
    assert translation["context_strategy"] == "off"
    assert translation["context_before"] == 0
    assert translation["context_after"] == 0
    assert translation["max_retries"] == 2
    assert translation["fallback_chain"] == []
