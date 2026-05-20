from __future__ import annotations

import argparse

import uvicorn

from video_subtitle.api.app import create_app
from video_subtitle.config.manager import ConfigManager
from video_subtitle.config.paths import AppPaths
from video_subtitle.utils.logger import configure_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="VideoSubtitle 后端服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=18923, type=int)
    parser.add_argument("--config", default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    paths = AppPaths.from_config_arg(args.config)
    configure_logging(paths.logs_dir())
    config = ConfigManager(paths)
    app = create_app(config)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
