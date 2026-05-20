from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class AppPaths:
    app_root: Path
    config_file: Path

    @classmethod
    def from_config_arg(cls, config_path: str | None = None) -> "AppPaths":
        root = Path(__file__).resolve().parents[2]
        if config_path:
            cfg = Path(config_path).expanduser()
            if not cfg.is_absolute():
                cfg = root / cfg
        else:
            cfg = cls._resolve_default_config(root)
        return cls(app_root=root, config_file=cfg)

    @staticmethod
    def _resolve_default_config(app_root: Path) -> Path:
        """根据运行环境确定配置文件路径。

        - 发布模式（embedded-python/backend 结构）：优先 release/config.json
        - 开发模式：使用项目根目录下的 config.json
        """
        # 检测是否为发布模式：app_root 是 .../embedded-python/backend
        if app_root.parent.name == "embedded-python" and app_root.name == "backend":
            # release 根目录（embedded-python/backend 的上级的上级）
            release_config = app_root.parent.parent / "config.json"
            if release_config.exists():
                return release_config
            legacy_config = app_root / "config.json"
            if legacy_config.exists():
                _migrate_config(legacy_config, release_config)
                return release_config
            return release_config
        return app_root / "config.json"

    def resolve_runtime_path(self, value: str | None, fallback_name: str) -> Path:
        if value:
            path = Path(value).expanduser()
            if path.is_absolute():
                return path
            return self.app_root / path
        return self.app_root / fallback_name

    def temp_dir(self) -> Path:
        path = Path(tempfile.gettempdir()) / "VideoSubtitle"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def logs_dir(self) -> Path:
        path = self.app_root / "logs"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def default_model_dir(self) -> Path:
        return self.app_root / "models"

    def ensure_parent_dirs(self) -> None:
        self.config_file.parent.mkdir(parents=True, exist_ok=True)

    def portable_config_exists(self) -> bool:
        return (self.app_root / "config.json").exists()

    def as_env(self) -> dict[str, str]:
        return {"VIDEOSUBTITLE_APP_ROOT": os.fspath(self.app_root)}


def _migrate_config(src: Path, dst: Path) -> None:
    """将旧位置的 config.json 移动到 release 根目录。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    src.replace(dst)
