from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any


SENSITIVE_KEY = re.compile(r"(?i)(api[-_]?key|access[-_]?token|secret|password)")
TOKEN_VALUE = re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")
TEXT_SUFFIXES = {".json", ".toml", ".yaml", ".yml", ".env", ".txt", ".md", ".ps1", ".py", ".js", ".html"}


def _contains_json_secret(value: Any) -> bool:
    if isinstance(value, dict):
        for key, item in value.items():
            if SENSITIVE_KEY.fullmatch(str(key)) and isinstance(item, str) and item.strip() not in {"", "********"}:
                return True
            if _contains_json_secret(item):
                return True
    elif isinstance(value, list):
        return any(_contains_json_secret(item) for item in value)
    return False


def validate(root: Path) -> list[str]:
    errors: list[str] = []
    forbidden = {"config.json", ".env", ".env.local"}
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        if path.name.lower() in forbidden and path.parent == root:
            errors.append(f"forbidden runtime configuration: {relative}")
            continue
        if path.suffix.lower() not in TEXT_SUFFIXES or path.stat().st_size > 5_000_000:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if path.suffix.lower() == ".json":
            try:
                if _contains_json_secret(json.loads(text)):
                    errors.append(f"non-empty secret field: {relative}")
            except json.JSONDecodeError:
                errors.append(f"invalid JSON artifact: {relative}")
        if TOKEN_VALUE.search(text):
            errors.append(f"token-like value: {relative}")
    return sorted(set(errors))


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: validate_public_artifact.py <artifact-dir>", file=sys.stderr)
        return 2
    root = Path(argv[1]).resolve()
    if not root.is_dir():
        print("artifact directory does not exist", file=sys.stderr)
        return 2
    errors = validate(root)
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print("Public artifact validation passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
