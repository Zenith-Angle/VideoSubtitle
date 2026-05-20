from __future__ import annotations

import re
from pathlib import Path
from typing import Any


LOG_LINE_RE = re.compile(
    r"^(?P<time>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) \[(?P<level>[A-Z]+)] (?P<logger>[^:]+): (?P<message>.*)$"
)


def parse_log_line(line: str) -> dict[str, Any] | None:
    text = line.strip()
    if not text:
        return None

    match = LOG_LINE_RE.match(text)
    if not match:
        return {"time": None, "level": "info", "logger": "", "message": text}

    level = match.group("level").lower()
    return {
        "time": match.group("time"),
        "level": "warn" if level == "warning" else level,
        "logger": match.group("logger"),
        "message": match.group("message"),
    }


def read_recent_logs(log_file: Path, limit: int = 200) -> list[dict[str, Any]]:
    if not log_file.exists():
        return []

    # 日志文件可能被后端进程持有，只做只读解析；无法解析的行保留原文，避免 UI 空白。
    lines = log_file.read_text(encoding="utf-8", errors="ignore").splitlines()[-limit:]
    entries = [entry for line in lines if (entry := parse_log_line(line))]
    return list(reversed(entries))
