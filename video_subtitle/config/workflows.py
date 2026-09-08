from __future__ import annotations

from typing import Any, Literal

WorkflowMode = Literal["single_track"]
# Old clients and saved configs remain readable; all resolve to the one workflow.
WORKFLOW_MODES = {"single_track", "basic", "advanced"}
DEEPSEEK_PROFILE_ID = "deepseek_flash"


def normalize_workflow_mode(value: object, *, default: str = "single_track") -> WorkflowMode:
    return "single_track"


def workflow_config_patch(mode: object = None) -> dict[str, Any]:
    return {
        "workflow": {"mode": "single_track"},
        "json_pipeline": {"mode": "single_track", "correction_enabled": False},
        "translation": {"subtitle_planning": {
            "enabled": False, "preprocess_enabled": False,
            "postprocess_enabled": False, "predictive_completion": False,
        }},
        "llm": {},
    }


def workflow_translation_settings(mode: object = None) -> dict[str, Any]:
    return workflow_config_patch()["translation"]
