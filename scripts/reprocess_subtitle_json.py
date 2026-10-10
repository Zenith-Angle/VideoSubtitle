from __future__ import annotations
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from video_subtitle.config.manager import ConfigManager
from video_subtitle.config.paths import AppPaths
from video_subtitle.domain.enums import InputType
from video_subtitle.services.task_service import ManagedTask, TaskService

def main() -> int:
    parser = argparse.ArgumentParser(description='从保留的 ASR / 字幕 JSON 直接恢复翻译')
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--source-json', required=True, type=Path)
    parser.add_argument('--media', required=True, type=Path)
    parser.add_argument('--profile', required=True)
    parser.add_argument('--content-profile', choices=('general', 'jav'), default='general')
    parser.add_argument('--target-language', default='zh')
    parser.add_argument('--source-language', default='ja')
    parser.add_argument('--task-id')
    args = parser.parse_args()
    config = ConfigManager(AppPaths(app_root=REPO_ROOT, config_file=args.config.resolve()))
    service = TaskService(config, {'content_profile': args.content_profile,
        'translation': {'target_language': args.target_language}, 'llm': {'fallback_chain': [args.profile]}})
    callbacks = ManagedTask(args.task_id or 'recovery', args.media, InputType.VIDEO)
    result = service.run_document(args.media, json.loads(args.source_json.read_text(encoding='utf-8')),
                                  args.source_language, None, callbacks)
    print(json.dumps(asdict(result), ensure_ascii=False, default=str, indent=2))
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
