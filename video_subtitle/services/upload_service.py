from __future__ import annotations

import json
import os
import re
import shutil
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncIterable, Iterable
from urllib.parse import unquote

from video_subtitle.utils.file_utils import AUDIO_EXTENSIONS, SUBTITLE_EXTENSIONS, VIDEO_EXTENSIONS


UPLOAD_STATUSES = {
    "uploading",
    "ready",
    "claimed",
    "running",
    "finished",
    "failed",
    "cancelled",
    "delete_pending",
}
MEDIA_KINDS = {
    **{extension: "video" for extension in VIDEO_EXTENSIONS},
    **{extension: "audio" for extension in AUDIO_EXTENSIONS},
    **{extension: "subtitle" for extension in SUBTITLE_EXTENSIONS},
}


def _timestamp(value: Any, fallback: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        if isinstance(value, str):
            try:
                return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
            except ValueError:
                pass
        return fallback


class UploadError(ValueError):
    """An upload request failed validation or could not be persisted."""

    def __init__(self, detail: str, status_code: int = 400):
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code


def sanitize_filename(raw_name: str | None) -> str:
    """Decode and reduce a client filename to a safe basename."""

    if not raw_name:
        raise UploadError("缺少上传文件名")
    try:
        name = unquote(raw_name)
    except Exception as exc:  # pragma: no cover - urllib is intentionally permissive
        raise UploadError("文件名无效") from exc
    name = name.replace("\\", "/").split("/")[-1].strip()
    if not name or name in {".", ".."} or any(ord(char) < 32 or ord(char) == 127 for char in name):
        raise UploadError("文件名无效")
    if name.startswith(".") and name.lower() in {".", ".."}:
        raise UploadError("文件名无效")
    if len(name) > 255:
        suffix = Path(name).suffix
        stem_limit = max(1, 255 - len(suffix))
        name = f"{Path(name).stem[:stem_limit]}{suffix}"
    return name


class UploadStore:
    """Durable, restart-safe store for browser uploads.

    Each upload lives in its own UUID directory and has one payload plus an
    atomically written metadata file.  The class deliberately has no FastAPI
    dependency so it can be tested directly and reused by the task registry.
    """

    def __init__(self, root: Path, *, max_size: int | None = None, max_upload_size: int | None = None):
        self.root = Path(root)
        configured = max_size if max_size is not None else max_upload_size
        if configured is None:
            configured = int(os.environ.get("VIDEOSUBTITLE_UPLOAD_MAX_BYTES", str(2 * 1024 * 1024 * 1024)))
        self.max_size = max(1, int(configured))
        self.root.mkdir(parents=True, exist_ok=True)

    def _directory(self, upload_id: str) -> Path:
        if not upload_id or Path(upload_id).name != upload_id or any(c in upload_id for c in "\\/"):
            raise UploadError("upload_id 无效", 404)
        return self.root / upload_id

    def _metadata_path(self, upload_id: str) -> Path:
        return self._directory(upload_id) / "metadata.json"

    def _payload_path(self, upload_id: str) -> Path:
        directory = self._directory(upload_id)
        record = self.metadata(upload_id)
        if record:
            try:
                filename = sanitize_filename(str(record.get("original_name") or ""))
            except UploadError:
                filename = "payload"
            named_payload = directory / "source" / filename
            if named_payload.is_file() or not (directory / "payload").is_file():
                return named_payload
        # Compatibility with uploads written before source filenames were kept.
        return directory / "payload"

    def _write_metadata(self, upload_id: str, metadata: dict[str, Any]) -> None:
        directory = self._directory(upload_id)
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / "metadata.json"
        temporary = directory / f".metadata.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(metadata, handle, ensure_ascii=False, separators=(",", ":"))
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(target)

    def metadata(self, upload_id: str) -> dict[str, Any] | None:
        try:
            path = self._metadata_path(upload_id)
        except UploadError:
            return None
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return None
        return value if isinstance(value, dict) else None

    # Explicit aliases keep the service convenient for callers that treat the
    # store as a repository rather than an HTTP implementation detail.
    get_metadata = metadata

    def recover(self) -> dict[str, dict[str, Any]]:
        """Read all valid metadata records without mutating the store."""

        records: dict[str, dict[str, Any]] = {}
        if not self.root.exists():
            return records
        for directory in self.root.iterdir():
            if not directory.is_dir():
                continue
            record = self.metadata(directory.name)
            if record is not None:
                records[directory.name] = record
        return records

    def validate_name(self, original_name: str | None) -> tuple[str, str]:
        name = sanitize_filename(original_name)
        suffix = Path(name).suffix.lower()
        kind = MEDIA_KINDS.get(suffix)
        if kind is None:
            raise UploadError(f"不支持的上传类型: {suffix or name}")
        return name, kind

    def validate_content_length(self, value: str | None) -> int:
        if value is None or not value.strip():
            raise UploadError("必须提供 Content-Length", 400)
        raw = value.strip()
        if re.fullmatch(r"[0-9]+", raw) is None:
            raise UploadError("Content-Length 无效", 400)
        try:
            length = int(raw, 10)
        except (TypeError, ValueError):
            raise UploadError("Content-Length 无效", 400) from None
        if length <= 0:
            raise UploadError("Content-Length 必须为正数", 400)
        if length > self.max_size:
            raise UploadError("上传文件超过大小限制", 413)
        return length

    async def save_stream(
        self,
        original_name: str | None,
        content_length: str | None,
        stream: AsyncIterable[bytes],
    ) -> dict[str, Any]:
        name, kind = self.validate_name(original_name)
        expected = self.validate_content_length(content_length)
        upload_id = uuid.uuid4().hex
        directory = self._directory(upload_id)
        temporary_payload = directory / ".uploading"
        now = time.time()
        metadata = {
            "original_name": name,
            "size": expected,
            "created_at": now,
            "updated_at": now,
            "last_accessed_at": now,
            "status": "uploading",
            "task_id": None,
            "kind": kind,
        }
        directory.mkdir(parents=True, exist_ok=False)
        try:
            self._write_metadata(upload_id, metadata)
            written = 0
            with temporary_payload.open("wb") as handle:
                async for chunk in stream:
                    if not isinstance(chunk, (bytes, bytearray, memoryview)):
                        raise UploadError("上传数据无效", 400)
                    data = bytes(chunk)
                    if not data:
                        continue
                    written += len(data)
                    if written > self.max_size or written > expected:
                        raise UploadError("上传文件超过声明大小或大小限制", 413)
                    handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            if written != expected:
                raise UploadError("上传内容长度与 Content-Length 不一致", 400)
            payload = self._payload_path(upload_id)
            payload.parent.mkdir(parents=True, exist_ok=True)
            temporary_payload.replace(payload)
            metadata.update({"size": written, "status": "ready", "updated_at": time.time()})
            self._write_metadata(upload_id, metadata)
            return {
                "upload_id": upload_id,
                "original_name": name,
                "size": written,
                "kind": kind,
            }
        except Exception:
            self._remove_directory(upload_id)
            raise

    def resolve(self, upload_id: str, *, ready_only: bool = True) -> tuple[Path, dict[str, Any]] | None:
        record = self.metadata(upload_id)
        if record is None:
            return None
        if ready_only and record.get("status") != "ready":
            return None
        payload = self._payload_path(upload_id)
        try:
            payload.resolve().relative_to(self._directory(upload_id).resolve())
            if not payload.is_file():
                return None
        except (OSError, ValueError):
            return None
        return payload, record

    def payload_path(self, upload_id: str) -> Path:
        return self._payload_path(upload_id)

    def claim(self, upload_id: str, task_id: str) -> dict[str, Any] | None:
        record = self.metadata(upload_id)
        if record is None or record.get("status") not in {"ready", "claimed"}:
            return None
        current_task = record.get("task_id")
        if current_task and current_task != task_id:
            return None
        record.update({"status": "claimed", "task_id": task_id, "updated_at": time.time()})
        self._write_metadata(upload_id, record)
        return record

    def touch(self, upload_id: str, status: str | None = None, *, task_id: str | None = None) -> bool:
        record = self.metadata(upload_id)
        if record is None:
            return False
        if status is not None:
            if status not in UPLOAD_STATUSES:
                raise ValueError(f"unknown upload status: {status}")
            record["status"] = status
        if task_id is not None:
            record["task_id"] = task_id
        record["updated_at"] = time.time()
        self._write_metadata(upload_id, record)
        return True

    def mark_accessed(self, upload_id: str) -> bool:
        record = self.metadata(upload_id)
        if record is None:
            return False
        now = time.time()
        record["last_accessed_at"] = now
        record["updated_at"] = now
        self._write_metadata(upload_id, record)
        return True

    def output_dir(self, upload_id: str) -> Path:
        directory = self._directory(upload_id) / "output"
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def _remove_directory(self, upload_id: str) -> bool:
        try:
            shutil.rmtree(self._directory(upload_id))
            return True
        except FileNotFoundError:
            return True
        except OSError:
            return False

    def delete(self, upload_id: str) -> bool:
        if self._remove_directory(upload_id):
            return True
        record = self.metadata(upload_id) or {
            "original_name": "",
            "size": 0,
            "created_at": time.time(),
            "last_accessed_at": time.time(),
            "task_id": None,
        }
        record.update({"status": "delete_pending", "updated_at": time.time()})
        try:
            self._write_metadata(upload_id, record)
        except OSError:
            pass
        return False

    def cleanup(self, live_upload_ids: Iterable[str] = (), *, now: float | None = None) -> list[str]:
        now = time.time() if now is None else now
        live = {str(item) for item in (live_upload_ids or ())}
        removed: list[str] = []
        if not self.root.exists():
            return removed
        for directory in list(self.root.iterdir()):
            if not directory.is_dir() or directory.name in live:
                continue
            record = self.metadata(directory.name)
            if record is None:
                age = now - directory.stat().st_mtime
                should_remove = age > 7 * 24 * 3600
            else:
                status = str(record.get("status", ""))
                updated = _timestamp(record.get("updated_at", record.get("created_at", 0)))
                accessed = _timestamp(record.get("last_accessed_at", updated), updated)
                age = now - max(updated, accessed)
                should_remove = status == "delete_pending" or (
                    status == "ready" and not record.get("task_id") and age > 24 * 3600
                ) or (status != "ready" and age > 7 * 24 * 3600)
            if should_remove and self.delete(directory.name):
                removed.append(directory.name)
        return removed
