"""检查本地模型目录是否满足 provider 启动要求。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from video_subtitle.infra.model_assets import check_all_model_assets, resolve_model_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="检查 VideoSubtitle 本地模型资源")
    parser.add_argument("--model-dir", default=None, help="模型目录，默认使用项目 models")
    parser.add_argument(
        "--required",
        action="append",
        default=[],
        help="仅将指定模型缺失视为失败；可重复使用。未指定时保持全量严格检查。",
    )
    args = parser.parse_args()

    model_dir = resolve_model_dir(args.model_dir)
    print(f"模型目录：{model_dir}")
    required = set(args.required)
    statuses = list(check_all_model_assets(model_dir))
    unknown = required - {status.name for status in statuses}
    if unknown:
        print(f"未知模型：{','.join(sorted(unknown))}")
        return 2
    failed = False
    for status in statuses:
        marker = "OK" if status.available else "MISSING"
        missing = f" missing={','.join(status.missing_files)}" if status.missing_files else ""
        print(f"[{marker}] {status.name} ({status.provider}) -> {status.path}{missing}")
        failed = failed or (
            not status.available
            and (not required or status.name in required)
        )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
