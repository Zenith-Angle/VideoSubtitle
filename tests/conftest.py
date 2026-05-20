from __future__ import annotations

import pytest

from video_subtitle.api.app import create_app
from video_subtitle.config.manager import ConfigManager
from video_subtitle.config.paths import AppPaths


@pytest.fixture
def config_manager(tmp_path):
    paths = AppPaths(app_root=tmp_path, config_file=tmp_path / "config.json")
    models = tmp_path / "models"
    models.mkdir()
    return ConfigManager(paths)


@pytest.fixture
def app(config_manager):
    return create_app(config_manager)
