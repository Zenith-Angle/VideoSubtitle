import pytest
from video_subtitle.config.workflows import normalize_workflow_mode, workflow_config_patch

@pytest.mark.parametrize("mode", [None, "direct", "single_track", "basic", "advanced"])
def test_legacy_modes_resolve_to_direct_without_overriding_service_preferences(mode):
    assert normalize_workflow_mode(mode) == "direct"
    assert workflow_config_patch(mode) == {"workflow": {"mode": "direct"}, "translation": {}, "llm": {}}
