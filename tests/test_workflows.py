from __future__ import annotations

from video_subtitle.config.workflows import workflow_config_patch, workflow_translation_settings


def test_basic_workflow_does_not_override_the_selected_provider_chain() -> None:
    patch = workflow_config_patch("basic")
    translation = patch["translation"]

    assert patch["workflow"]["mode"] == "basic"
    assert "fallback_chain" not in patch["llm"]
    assert "translation_profile" not in translation
    assert "profiles" not in patch["llm"]
    assert translation["segmentation_mode"] == "basic"
    assert translation["style"] == "natural_subtitle"
    assert translation["subtitle_planning"]["enabled"] is False
    assert patch["json_pipeline"] == {"mode": "basic", "correction_enabled": False}
    assert patch["llm"]["timeout"] == 300


def test_advanced_workflow_is_two_whole_document_calls_without_provider_override() -> None:
    patch = workflow_config_patch("advanced")
    translation = workflow_translation_settings("advanced")
    pipeline = patch["json_pipeline"]

    assert "fallback_chain" not in translation
    assert translation["subtitle_planning"]["enabled"] is False
    assert translation["subtitle_planning"]["preprocess_enabled"] is False
    assert translation["subtitle_planning"]["postprocess_enabled"] is False
    assert pipeline["mode"] == "advanced"
    assert pipeline["correction_enabled"] is True
    assert pipeline["tracks"] == [
        {"id": "primary", "preset": "$primary", "language": "requested"},
        {"id": "sensevoice-auto", "preset": "sensevoice-optimized", "language": "auto"},
        {"id": "large-v3-turbo", "preset": "large-v3-turbo", "language": "requested"},
    ]
