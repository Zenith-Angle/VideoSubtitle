from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any


SENSITIVE_KEY = re.compile(r"(?i)(api[-_]?key|access[-_]?token|secret|password)")
TOKEN_VALUE = re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")
WINDOWS_ABSOLUTE_PATH = re.compile(r"(?i)(?<![A-Za-z0-9_])[A-Z]:\\")
PUBLIC_UI_PATH_EXAMPLES = (
    r"E:\媒体\video.mp4",
    r"E:\媒体目录",
    r"E:\\媒体\\video.mp4",
    r"E:\\媒体目录",
)
TEXT_SUFFIXES = {".json", ".toml", ".yaml", ".yml", ".env", ".txt", ".md", ".ps1", ".py", ".js", ".html"}
FORBIDDEN_RUNTIME_PATHS = {
    "embedded-python/backend/cache",
    "embedded-python/backend/logs",
    "embedded-python/logs",
}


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


def _contains_private_windows_path(text: str) -> bool:
    sanitized = text
    for example in PUBLIC_UI_PATH_EXAMPLES:
        sanitized = sanitized.replace(example, "")
    return WINDOWS_ABSOLUTE_PATH.search(sanitized) is not None


def validate(root: Path) -> list[str]:
    errors: list[str] = []
    forbidden = {"config.json", ".env", ".env.local"}
    for relative in FORBIDDEN_RUNTIME_PATHS:
        if root.joinpath(*relative.split("/")).exists():
            errors.append(f"forbidden runtime state: {relative}")
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        relative_display = relative.as_posix()
        if path.name.lower() in forbidden:
            errors.append(f"forbidden runtime configuration: {relative_display}")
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
                    errors.append(f"non-empty secret field: {relative_display}")
            except json.JSONDecodeError:
                errors.append(f"invalid JSON artifact: {relative_display}")
        if TOKEN_VALUE.search(text):
            errors.append(f"token-like value: {relative_display}")
        is_embedded_library = relative.parts[:1] == ("embedded-python",) and relative.parts[:2] != (
            "embedded-python",
            "backend",
        )
        if not is_embedded_library and _contains_private_windows_path(text):
            errors.append(f"absolute Windows path: {relative_display}")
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
