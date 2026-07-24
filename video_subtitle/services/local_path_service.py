from __future__ import annotations

import os
import string
from itertools import islice
from pathlib import Path


class LocalPathBrowseError(RuntimeError):
    pass


def _roots() -> list[str]:
    if os.name == "nt":
        return [f"{letter}:\\" for letter in string.ascii_uppercase if Path(f"{letter}:\\").exists()]
    return ["/"]


def _starting_directory(raw_path: str | None) -> Path:
    if not raw_path:
        return Path.home().resolve()
    candidate = Path(raw_path).expanduser()
    if not candidate.is_absolute():
        raise LocalPathBrowseError("本机路径必须是绝对路径")
    if candidate.is_file():
        candidate = candidate.parent
    if not candidate.exists():
        raise LocalPathBrowseError("本机路径不存在")
    if not candidate.is_dir():
        raise LocalPathBrowseError("本机路径不是目录")
    return candidate.resolve()


def browse_local_paths(raw_path: str | None, *, limit: int = 500) -> dict:
    directory = _starting_directory(raw_path)
    try:
        sampled = list(islice(directory.iterdir(), limit + 1))
        truncated = len(sampled) > limit
        children = sorted(
            sampled[:limit],
            key=lambda item: (not item.is_dir(), item.name.casefold()),
        )
    except PermissionError as exc:
        raise LocalPathBrowseError("没有权限读取该目录") from exc
    except OSError as exc:
        raise LocalPathBrowseError("无法读取该目录") from exc

    entries: list[dict] = []
    for child in children[:limit]:
        try:
            is_dir = child.is_dir()
            size = None if is_dir else child.stat().st_size
        except OSError:
            continue
        entries.append(
            {
                "name": child.name,
                "path": str(child.resolve()),
                "is_dir": is_dir,
                "size": size,
            }
        )

    parent = directory.parent
    return {
        "current_path": str(directory),
        "parent_path": str(parent) if parent != directory else None,
        "roots": _roots(),
        "entries": entries,
        "truncated": truncated,
    }
