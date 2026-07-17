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
    assert patch["asr_consensus"]["enabled"] is False
    assert patch["llm"]["profiles"]["deepseek_flash"]["thinking"] == "enabled"
    assert patch["llm"]["profiles"]["deepseek_flash"]["reasoning_effort"] == "max"
    assert patch["llm"]["timeout"] == 300


def test_advanced_workflow_matches_frozen_research_settings() -> None:
    patch = workflow_config_patch("advanced")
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
    assert translation["subtitle_planning"]["preprocess_enabled"] is True
    assert translation["subtitle_planning"]["postprocess_enabled"] is False
    assert translation["subtitle_planning"]["predictive_completion"] is False
    assert patch["asr_consensus"]["enabled"] is True
    assert patch["asr_consensus"]["request_scope"] == "full"
    assert patch["asr_consensus"]["full_thinking"] == "enabled"
    assert patch["asr_consensus"]["full_reasoning_effort"] == "max"
    assert patch["asr_consensus"]["candidates"] == [
        {"id": "primary", "preset": "$primary", "language": "requested"},
        {"id": "sensevoice-auto", "preset": "sensevoice-optimized", "language": "auto"},
        {"id": "large-v3-turbo", "preset": "large-v3-turbo", "language": "requested"},
    ]
