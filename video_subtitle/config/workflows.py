from __future__ import annotations

import copy
from typing import Any, Literal


WorkflowMode = Literal["basic", "advanced"]
WORKFLOW_MODES = {"basic", "advanced"}
DEEPSEEK_PROFILE_ID = "deepseek_flash"

_PLANNING_DISABLED = {
    "enabled": False,
    "preprocess_enabled": False,
    "postprocess_enabled": False,
    "predictive_completion": False,
}

_JSON_PIPELINE = {
    "basic": {
        "mode": "basic",
        "correction_enabled": False,
    },
    "advanced": {
        "mode": "advanced",
        "correction_enabled": True,
        "tracks": [
            {"id": "primary", "preset": "$primary", "language": "requested"},
            {"id": "sensevoice-auto", "preset": "sensevoice-optimized", "language": "auto"},
            {"id": "large-v3-turbo", "preset": "large-v3-turbo", "language": "requested"},
        ],
    },
}

_COMMON_TRANSLATION = {
    "batch_size": 24,
    "max_batch_chars": 0,
    "context_before": 0,
    "context_after": 0,
    "scene_gap_seconds": 30.0,
    "max_retries": 2,
    "concurrency": 1,
    "context_strategy": "off",
    "subtitle_planning": _PLANNING_DISABLED,
}

_WORKFLOW_TRANSLATION = {
    "basic": {
        **_COMMON_TRANSLATION,
        "style": "natural_subtitle",
        "segmentation_mode": "basic",
    },
    "advanced": {
        "subtitle_planning": _PLANNING_DISABLED,
    },
}


def normalize_workflow_mode(value: object, *, default: WorkflowMode = "basic") -> WorkflowMode:
    mode = str(value or "").strip().lower()
    return mode if mode in WORKFLOW_MODES else default


def workflow_config_patch(mode: object) -> dict[str, Any]:
    resolved = normalize_workflow_mode(mode)
    return {
        "workflow": {"mode": resolved},
        "json_pipeline": copy.deepcopy(_JSON_PIPELINE[resolved]),
        "translation": copy.deepcopy(_WORKFLOW_TRANSLATION[resolved]),
        "llm": {
            "timeout": 300,
        },
    }


def workflow_translation_settings(mode: object) -> dict[str, Any]:
    resolved = normalize_workflow_mode(mode)
    return copy.deepcopy(_WORKFLOW_TRANSLATION[resolved])
