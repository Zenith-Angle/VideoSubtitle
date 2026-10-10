"""Freeze settings and path resolution for a single task."""
from __future__ import annotations
import copy
from pathlib import Path
from typing import Any
from .manager import ConfigManager


def merge_config(base: dict, patch: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in patch.items():
        result[key] = merge_config(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else copy.deepcopy(value)
    return result


class TaskConfigSnapshot:
    def __init__(self, base: ConfigManager, patch: dict[str, Any]):
        self._base = base
        self._snapshot = merge_config(base.get(), patch)

    def get(self):
        return copy.deepcopy(self._snapshot)

    def model_dir(self) -> Path:
        return ConfigManager.model_dir(self)

    def cache_dir(self) -> Path:
        return ConfigManager.cache_dir(self)

    def ffmpeg_path(self) -> str:
        return ConfigManager.ffmpeg_path(self)

    def ffprobe_path(self) -> str:
        return ConfigManager.ffprobe_path(self)

    def __getattr__(self, name):
        return getattr(self._base, name)
