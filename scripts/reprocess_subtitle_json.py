from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from video_subtitle.config.manager import ConfigManager
from video_subtitle.config.paths import AppPaths
from video_subtitle.services.postprocess_service import reprocess_translation_from_json


def main() -> int:
    parser = argparse.ArgumentParser(description="从已有 ASR JSON 恢复字幕翻译后处理")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--source-json", required=True, type=Path)
    parser.add_argument("--media", required=True, type=Path)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--content-profile", choices=("general", "jav"), default="general")
    parser.add_argument("--target-language", default="zh")
    parser.add_argument("--source-language", default="ja")
    parser.add_argument("--task-id")
    args = parser.parse_args()

    paths = AppPaths(app_root=REPO_ROOT, config_file=args.config.resolve())
    result = reprocess_translation_from_json(
        ConfigManager(paths),
        source_json=args.source_json,
        media_path=args.media,
        profile_id=args.profile,
        content_profile=args.content_profile,
        target_language=args.target_language,
        source_language=args.source_language,
        task_id=args.task_id,
    )
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
