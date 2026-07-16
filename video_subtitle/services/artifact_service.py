from __future__ import annotations

import hashlib
import json
import os
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from video_subtitle.utils.file_utils import atomic_write_text, sanitize_model_token


SIDECAR_SUFFIX = ".videosubtitle.json"
SCHEMA = "videosubtitle-artifact/v1"


def sidecar_path(target: Path) -> Path:
    return target.with_name(f".{target.name}{SIDECAR_SUFFIX}")


def _candidate_paths(preferred: Path, selected_model: str | None):
    yield preferred
    token = sanitize_model_token(selected_model)
    stem = preferred.stem
    yield preferred.with_name(f"{stem}_{token}{preferred.suffix}")
    index = 2
    while True:
        yield preferred.with_name(f"{stem}_{token}_{index}{preferred.suffix}")
        index += 1


@dataclass
class OutputReservation:
    """Exclusive ownership of one subtitle output until commit or abort."""

    path: Path
    reservation_token: str
    role: str = "subtitle"
    source: str | None = None
    task: str | None = None
    selected_model: str | None = None
    _committed: bool = False

    @property
    def target(self) -> Path:
        return self.path

    @property
    def sidecar(self) -> Path:
        return sidecar_path(self.path)

    @classmethod
    def reserve(
        cls,
        preferred: Path,
        *,
        selected_model: str | None = None,
        role: str = "subtitle",
        source: str | Path | None = None,
        task: str | None = None,
    ) -> "OutputReservation":
        preferred = Path(preferred)
        preferred.parent.mkdir(parents=True, exist_ok=True)
        token = uuid.uuid4().hex
        for candidate in _candidate_paths(preferred, selected_model):
            if sidecar_path(candidate).exists():
                continue
            try:
                fd = os.open(candidate, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                continue
            try:
                with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                    handle.write(token)
                    handle.flush()
                    os.fsync(handle.fileno())
            except Exception:
                try:
                    candidate.unlink(missing_ok=True)
                except OSError:
                    pass
                raise
            return cls(
                candidate,
                token,
                role=role,
                source=str(source) if source is not None else None,
                task=task,
                selected_model=selected_model,
            )
        raise RuntimeError(f"无法为输出保留唯一文件名: {preferred}")

    def _owns_placeholder(self) -> bool:
        try:
            return self.path.read_text(encoding="utf-8") == self.reservation_token
        except (OSError, UnicodeError):
            return False

    def commit_text(self, text: str) -> Path:
        if self._committed:
            raise RuntimeError("输出 reservation 已提交")
        temp = self.path.with_name(f".{self.path.name}.{uuid.uuid4().hex}.tmp")
        payload = text if isinstance(text, str) else str(text)
        encoded = payload.encode("utf-8")
        digest = hashlib.sha256(encoded).hexdigest()
        metadata: dict[str, Any] = {
            "schema": SCHEMA,
            "schema_version": 1,
            "role": self.role,
            "source": self.source,
            "source_path": self.source,
            "task": self.task,
            "task_id": self.task,
            "selected_model": self.selected_model,
            "reservation_token": self.reservation_token,
            "expected_sha256": digest,
            "expected_size": len(encoded),
            "expected": {"sha256": digest, "size": len(encoded)},
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        try:
            if not self._owns_placeholder():
                raise RuntimeError("输出 reservation 不再拥有目标占位")
            with temp.open("w", encoding="utf-8", newline="\n") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            if not self._owns_placeholder():
                raise RuntimeError("输出 reservation 在提交前失去所有权")
            atomic_write_text(self.sidecar, json.dumps(metadata, ensure_ascii=False, sort_keys=True))
            if not self._owns_placeholder():
                raise RuntimeError("输出 reservation 在提交时失去所有权")
            os.replace(temp, self.path)
            self._committed = True
            return self.path
        except Exception:
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass
            self.abort()
            raise

    def abort(self) -> None:
        if self._committed:
            return
        if self._owns_placeholder():
            try:
                self.path.unlink(missing_ok=True)
            except OSError:
                pass
        # A sidecar can be ours only if it contains our token. Never remove a
        # sidecar belonging to a later owner/user replacement.
        try:
            payload = json.loads(self.sidecar.read_text(encoding="utf-8"))
            if payload.get("reservation_token") == self.reservation_token:
                self.sidecar.unlink(missing_ok=True)
        except (OSError, UnicodeError, json.JSONDecodeError, AttributeError):
            pass

    def __enter__(self) -> "OutputReservation":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None or not self._committed:
            self.abort()


def reserve_output(preferred: Path, **kwargs: Any) -> OutputReservation:
    return OutputReservation.reserve(preferred, **kwargs)


reserve_output_path = reserve_output
reserve = reserve_output


__all__ = ["OutputReservation", "reserve_output", "reserve_output_path", "reserve", "sidecar_path", "SCHEMA"]
