from __future__ import annotations

from typing import Any, Literal

WorkflowMode = Literal["direct"]
# Old clients and saved configs remain readable; all resolve to the one workflow.
WORKFLOW_MODES = {"direct", "single_track", "basic", "advanced"}
DEEPSEEK_PROFILE_ID = "deepseek_flash"


def normalize_workflow_mode(value: object, *, default: str = "direct") -> WorkflowMode:
    return "direct"


def workflow_config_patch(mode: object = None) -> dict[str, Any]:
    return {"workflow": {"mode": "direct"}, "translation": {}, "llm": {}}


def workflow_translation_settings(mode: object = None) -> dict[str, Any]:
    return workflow_config_patch()["translation"]
