from __future__ import annotations

from dataclasses import dataclass

from video_subtitle.config.manager import ConfigManager
from video_subtitle.services.batch_service import BatchRegistry
from video_subtitle.services.task_service import TaskRegistry


@dataclass
class AppState:
    config: ConfigManager
    tasks: TaskRegistry
    batches: BatchRegistry


state: AppState | None = None


def init_state(config: ConfigManager) -> AppState:
    global state
    tasks = TaskRegistry(config)
    state = AppState(config=config, tasks=tasks, batches=BatchRegistry(tasks))
    return state


def get_state() -> AppState:
    if state is None:
        raise RuntimeError("应用状态尚未初始化")
    return state
