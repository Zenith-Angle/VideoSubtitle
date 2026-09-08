from __future__ import annotations

import pytest
from video_subtitle.config.workflows import normalize_workflow_mode, workflow_config_patch

@pytest.mark.parametrize("mode", [None, "single_track", "basic", "advanced"])
def test_one_workflow_preserves_provider_quality_settings(mode):
    assert normalize_workflow_mode(mode) == "single_track"
    patch = workflow_config_patch(mode)
    assert patch["workflow"]["mode"] == "single_track"
    assert patch["json_pipeline"] == {"mode": "single_track", "correction_enabled": False}
    assert patch["llm"] == {}
    assert "tracks" not in patch["json_pipeline"]
    assert set(patch["translation"]) == {"subtitle_planning"}
    assert all(not enabled for enabled in patch["translation"]["subtitle_planning"].values())
