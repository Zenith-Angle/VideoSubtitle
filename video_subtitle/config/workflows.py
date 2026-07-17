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

_PLANNING_CONSERVATIVE_PRE = {
    "enabled": True,
    "preprocess_enabled": True,
    "postprocess_enabled": False,
    "predictive_completion": False,
    "repair_threshold": 0.9,
    "completion_threshold": 0.96,
    "predictive_threshold": 1.0,
    "max_expansion_ratio": 1.8,
}

_ASR_CONSENSUS = {
    "basic": {"enabled": False},
    "advanced": {
        "enabled": True,
        "candidates": [
            {"id": "primary", "preset": "$primary", "language": "requested"},
            {"id": "sensevoice-auto", "preset": "sensevoice-optimized", "language": "auto"},
            {"id": "large-v3-turbo", "preset": "large-v3-turbo", "language": "requested"},
        ],
        "min_usable_tracks": 2,
        "max_window_cues": 24,
        "max_window_seconds": 60.0,
        "scene_gap_seconds": 15.0,
        "evidence_time_tolerance_seconds": 2.0,
        "max_expansion_ratio": 1.8,
        "request_scope": "full",
        "full_max_tokens": 8192,
        "full_timeout_seconds": 900.0,
        "full_max_input_chars": 240000,
        "full_thinking": "enabled",
        "full_reasoning_effort": "max",
        "schema_version": "asr-consensus-v3-delta",
        "prompt_version": "asr-consensus-prompt-v8-full-context",
    },
}

_COMMON_TRANSLATION = {
    "enabled": True,
    "batch_size": 24,
    "max_batch_chars": 0,
    "context_before": 0,
    "context_after": 0,
    "scene_gap_seconds": 30.0,
    "max_retries": 2,
    "concurrency": 1,
    "context_strategy": "off",
    "primary_profile": DEEPSEEK_PROFILE_ID,
    "translation_profile": DEEPSEEK_PROFILE_ID,
    "fallback_chain": [],
    "subtitle_planning": _PLANNING_DISABLED,
}

_WORKFLOW_TRANSLATION = {
    "basic": {
        **_COMMON_TRANSLATION,
        "style": "natural_subtitle",
        "segmentation_mode": "basic",
    },
    "advanced": {
        **_COMMON_TRANSLATION,
        "style": "faithful",
        "segmentation_mode": "conservative",
        "subtitle_planning": _PLANNING_CONSERVATIVE_PRE,
    },
}


def normalize_workflow_mode(value: object, *, default: WorkflowMode = "basic") -> WorkflowMode:
    mode = str(value or "").strip().lower()
    return mode if mode in WORKFLOW_MODES else default


def workflow_config_patch(mode: object) -> dict[str, Any]:
    resolved = normalize_workflow_mode(mode)
    return {
        "workflow": {"mode": resolved},
        "asr_consensus": copy.deepcopy(_ASR_CONSENSUS[resolved]),
        "translation": copy.deepcopy(_WORKFLOW_TRANSLATION[resolved]),
        "llm": {
            "fallback_chain": [DEEPSEEK_PROFILE_ID],
            "timeout": 300,
            "profiles": {
                DEEPSEEK_PROFILE_ID: {
                    "thinking": "enabled",
                    "reasoning_effort": "max",
                }
            },
        },
    }


def workflow_translation_settings(mode: object) -> dict[str, Any]:
    resolved = normalize_workflow_mode(mode)
    return copy.deepcopy(_WORKFLOW_TRANSLATION[resolved])
