from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from video_subtitle.utils.file_utils import TEMP_TREE_NAME, atomic_write_text, sanitize_model_token


SIDECAR_SUFFIX = ".videosubtitle.json"
SCHEMA = "videosubtitle-artifact/v1"
PUBLISH_SCHEMA = "videosubtitle-publish/v1"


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


def canonical_path(path: Path | str) -> Path:
    """Return an absolute, normalized path without requiring the file to exist."""

    return Path(path).expanduser().resolve(strict=False)


def source_workspace_key(source_path: Path | str) -> str:
    """Build a readable, collision-resistant key for one canonical source path."""

    source = canonical_path(source_path)
    # Keep the source stem visible for operators while using the complete path
    # (including extension) as the collision boundary.
    readable = sanitize_model_token(source.stem)
    digest = hashlib.sha256(os.path.normcase(str(source)).encode("utf-8")).hexdigest()[:16]
    return f"{readable}-{digest}"


@dataclass(frozen=True)
class OutputLayout:
    """Stable per-source intermediate and publish locations.

    ``output_dir`` selects the parent of the dedicated temporary tree. A task
    run never writes intermediates directly beside the source or into the
    selected directory.
    """

    source_path: Path
    temp_root: Path
    source_key: str
    run_id: str
    run_dir: Path
    publish_dir: Path
    final_output_dir: Path

    @classmethod
    def for_source(
        cls,
        source_path: Path | str,
        *,
        output_dir: Path | str | None = None,
        task_id: str | None = None,
        managed_output_dir: Path | str | None = None,
    ) -> "OutputLayout":
        source = canonical_path(source_path)
        # Browser uploads have no usable local source workspace. Their managed
        # output root is the only final-output exception and also a suitable
        # parent for the isolated temporary tree.
        selected_parent = canonical_path(
            managed_output_dir if managed_output_dir is not None else output_dir
            if output_dir is not None else source.parent
        )
        temp_root = selected_parent / TEMP_TREE_NAME
        key = source_workspace_key(source)
        run_id = str(task_id or uuid.uuid4().hex)
        workspace = temp_root / key
        return cls(
            source_path=source,
            temp_root=temp_root,
            source_key=key,
            run_id=run_id,
            run_dir=workspace / "runs" / run_id,
            publish_dir=workspace / "publish",
            final_output_dir=canonical_path(managed_output_dir) if managed_output_dir is not None else source.parent,
        )

    # Short aliases make call sites readable and are intentionally properties,
    # not eager directory creation.
    @property
    def intermediates_dir(self) -> Path:
        return self.run_dir

    @property
    def final_target_dir(self) -> Path:
        return self.final_output_dir

    def ensure(self) -> "OutputLayout":
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.publish_dir.mkdir(parents=True, exist_ok=True)
        self.final_output_dir.mkdir(parents=True, exist_ok=True)
        return self


def build_output_layout(
    source_path: Path | str,
    *,
    output_dir: Path | str | None = None,
    task_id: str | None = None,
    managed_output_dir: Path | str | None = None,
) -> OutputLayout:
    """Compatibility-friendly constructor for the per-source output layout."""

    return OutputLayout.for_source(
        source_path,
        output_dir=output_dir,
        task_id=task_id,
        managed_output_dir=managed_output_dir,
    )


class PublishError(RuntimeError):
    """Raised when a final subtitle cannot be proven safe to publish."""


def _fingerprint_bytes(payload: bytes) -> tuple[str, int]:
    return hashlib.sha256(payload).hexdigest(), len(payload)


def _metadata_fingerprint(payload: dict[str, Any]) -> tuple[str | None, int | None]:
    expected = payload.get("expected") if isinstance(payload.get("expected"), dict) else {}
    digest = payload.get("sha256") or payload.get("expected_sha256") or expected.get("sha256")
    size = payload.get("size")
    if size is None:
        size = payload.get("expected_size", expected.get("size"))
    try:
        parsed_size = int(size) if size is not None else None
    except (TypeError, ValueError):
        parsed_size = None
    return (str(digest) if digest else None, parsed_size)


class FinalSubtitlePublisher:
    """Publish one translated SRT to its exact final target.

    The publisher deliberately does not modify ``OutputReservation``. New
    targets still go through that API and are accepted only when it returns the
    exact requested path; existing targets require a valid application-owned
    manifest and an unchanged content fingerprint.
    """

    def __init__(
        self,
        publish_dir: Path | str | None = None,
        *,
        lock_root: Path | str | None = None,
        lock_timeout: float = 8.0,
        poll_interval: float = 0.05,
    ) -> None:
        self.publish_dir = Path(publish_dir) if publish_dir is not None else None
        self.lock_root = Path(lock_root) if lock_root is not None else Path(tempfile.gettempdir()) / "VideoSubtitle" / "publish-locks"
        self.lock_timeout = max(0.0, float(lock_timeout))
        self.poll_interval = max(0.01, float(poll_interval))

    def _manifest_path(self, publish_dir: Path, target: Path) -> Path:
        return publish_dir / f"{target.name}{SIDECAR_SUFFIX}"

    def _read_json(self, path: Path) -> dict[str, Any] | None:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            return None
        return payload if isinstance(payload, dict) else None

    def _write_manifest(self, path: Path, payload: dict[str, Any]) -> None:
        atomic_write_text(path, json.dumps(payload, ensure_ascii=False, sort_keys=True))

    def _publish_metadata(
        self,
        *,
        source: Path,
        target: Path,
        digest: str,
        size: int,
        task_id: str | None,
    ) -> dict[str, Any]:
        return {
            "schema": PUBLISH_SCHEMA,
            "schema_version": 1,
            "state": "committed",
            "role": "translation",
            "source": str(source),
            "source_path": str(source),
            "target": str(target),
            "target_path": str(target),
            "sha256": digest,
            "size": size,
            "expected_sha256": digest,
            "expected_size": size,
            "task": task_id,
            "task_id": task_id,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }

    def _recover_pending_manifest(
        self,
        manifest: Path,
        target: Path,
        payload: dict[str, Any],
        actual: tuple[str, int] | None,
    ) -> dict[str, Any] | None:
        if payload.get("state") != "pending":
            return payload
        previous = payload.get("previous")
        next_metadata = payload.get("next")
        if previous is None and isinstance(next_metadata, dict):
            if actual is None:
                manifest.unlink(missing_ok=True)
                return None
            if _metadata_fingerprint(next_metadata) == actual:
                self._write_manifest(manifest, next_metadata)
                return next_metadata
            raise PublishError(f"首次发布事务期间字幕被外部修改，拒绝继续: {target}")
        if not isinstance(previous, dict) or not isinstance(next_metadata, dict) or actual is None:
            raise PublishError(f"发布事务状态损坏，拒绝继续: {target}")
        if _metadata_fingerprint(next_metadata) == actual:
            self._write_manifest(manifest, next_metadata)
            return next_metadata
        if _metadata_fingerprint(previous) == actual:
            self._write_manifest(manifest, previous)
            return previous
        raise PublishError(f"发布事务期间字幕被外部修改，拒绝继续: {target}")

    def _valid_owner(
        self,
        payload: dict[str, Any] | None,
        *,
        source: Path,
        target: Path,
        actual: tuple[str, int],
        allow_legacy_target: bool = False,
    ) -> bool:
        if not payload or payload.get("role") != "translation":
            return False
        if payload.get("schema") not in {SCHEMA, PUBLISH_SCHEMA}:
            return False
        raw_source = payload.get("source") or payload.get("source_path")
        if not raw_source:
            return False
        try:
            if canonical_path(raw_source) != source:
                return False
        except (OSError, ValueError, TypeError):
            return False
        raw_target = payload.get("target") or payload.get("target_path")
        if raw_target:
            try:
                if canonical_path(raw_target) != target:
                    return False
            except (OSError, ValueError, TypeError):
                return False
        elif not allow_legacy_target:
            return False
        digest, size = _metadata_fingerprint(payload)
        return digest == actual[0] and size == actual[1]

    @contextmanager
    def _target_lock(self, target: Path) -> Iterator[None]:
        self.lock_root.mkdir(parents=True, exist_ok=True)
        canonical_target = canonical_path(target)
        lock_name = hashlib.sha256(
            os.path.normcase(str(canonical_target)).encode("utf-8")
        ).hexdigest() + ".lock"
        lock_path = self.lock_root / lock_name
        handle = lock_path.open("a+b")
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
            os.fsync(handle.fileno())
        handle.seek(0)
        deadline = time.monotonic() + self.lock_timeout
        acquired = False
        try:
            while not acquired:
                try:
                    handle.seek(0)
                    if os.name == "nt":
                        import msvcrt

                        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    acquired = True
                except (BlockingIOError, OSError):
                    if time.monotonic() >= deadline:
                        raise PublishError(f"发布目标正被其他任务占用: {target}")
                    time.sleep(self.poll_interval)
            yield
        finally:
            try:
                if acquired:
                    handle.seek(0)
                    if os.name == "nt":
                        import msvcrt

                        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            finally:
                handle.close()

    def _staging_dir(self, target: Path, preferred: Path) -> Path:
        preferred = canonical_path(preferred)
        if os.path.normcase(preferred.anchor) == os.path.normcase(target.anchor):
            return preferred
        return target.parent / TEMP_TREE_NAME / ".publish-staging"

    def _atomic_write_bytes(self, target: Path, payload: bytes, staging_dir: Path) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        staging_dir = self._staging_dir(target, staging_dir)
        staging_dir.mkdir(parents=True, exist_ok=True)
        temporary = staging_dir / f".{target.name}.{uuid.uuid4().hex}.tmp"
        try:
            with temporary.open("wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)

    def _create_exact_target(self, target: Path, payload: bytes, staging_dir: Path) -> None:
        """Publish complete bytes atomically without a partial target placeholder."""

        target.parent.mkdir(parents=True, exist_ok=True)
        staging_dir = self._staging_dir(target, staging_dir)
        staging_dir.mkdir(parents=True, exist_ok=True)
        temporary = staging_dir / f".{target.name}.{uuid.uuid4().hex}.tmp"
        try:
            with temporary.open("wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.link(temporary, target)
            except FileExistsError as exc:
                raise PublishError(f"精确发布目标已被占用，拒绝自动改名: {target}") from exc
        finally:
            temporary.unlink(missing_ok=True)

    def _publish_bytes(
        self,
        payload: bytes,
        *,
        source_path: Path | str,
        target_path: Path | str,
        publish_dir: Path | str,
        task_id: str | None = None,
    ) -> Path:
        source = canonical_path(source_path)
        target = canonical_path(target_path)
        publish = canonical_path(publish_dir)
        manifest = self._manifest_path(publish, target)
        sidecar = sidecar_path(target)
        digest, size = _fingerprint_bytes(payload)
        next_metadata = self._publish_metadata(
            source=source,
            target=target,
            digest=digest,
            size=size,
            task_id=task_id,
        )
        with self._target_lock(target):
            # Read the target only after acquiring the canonical-target lock;
            # otherwise a concurrent writer could change the bytes between the
            # ownership check and our atomic replacement.
            actual_target = None
            if target.is_file():
                try:
                    actual_target = _fingerprint_bytes(target.read_bytes())
                except OSError as exc:
                    raise PublishError(f"无法读取既有字幕目标: {target}") from exc
            existing_manifest = self._read_json(manifest)
            if existing_manifest is not None:
                existing_manifest = self._recover_pending_manifest(
                    manifest,
                    target,
                    existing_manifest,
                    actual_target,
                )
            legacy = self._read_json(sidecar) if sidecar.exists() else None
            if target.exists():
                owner = existing_manifest
                owner_is_legacy = bool(owner and not (owner.get("target") or owner.get("target_path")))
                if owner is not None and owner_is_legacy:
                    if actual_target is None or not self._valid_owner(
                        owner,
                        source=source,
                        target=target,
                        actual=actual_target,
                        allow_legacy_target=True,
                    ):
                        raise PublishError(f"旧发布清单无法证明归属，拒绝覆盖: {target}")
                    owner = {
                        **owner,
                        "target": str(target),
                        "target_path": str(target),
                    }
                if owner is None and legacy is not None:
                    if actual_target is None or not self._valid_owner(
                        legacy,
                        source=source,
                        target=target,
                        actual=actual_target,
                        allow_legacy_target=True,
                    ):
                        raise PublishError(f"既有字幕或旧元数据无法证明归属，拒绝覆盖: {target}")
                    owner = {**legacy, "target": str(target), "target_path": str(target)}
                if owner is None or actual_target is None or not self._valid_owner(
                    owner,
                    source=source,
                    target=target,
                    actual=actual_target,
                ):
                    raise PublishError(f"既有字幕或发布清单无法证明归属，拒绝覆盖: {target}")
                pending = {
                    "schema": PUBLISH_SCHEMA,
                    "schema_version": 1,
                    "state": "pending",
                    "role": "translation",
                    "source": str(source),
                    "target": str(target),
                    "previous": owner,
                    "next": next_metadata,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }
                publish.mkdir(parents=True, exist_ok=True)
                self._write_manifest(manifest, pending)
                try:
                    self._atomic_write_bytes(target, payload, publish / ".staging")
                    self._write_manifest(manifest, next_metadata)
                except Exception as exc:
                    # Never overwrite again during recovery: an external editor
                    # may have changed the target after our write. The pending
                    # manifest is reconciled by hash on the next run.
                    raise PublishError(f"最终字幕发布失败，已保留可恢复事务: {target}") from exc
                sidecar.unlink(missing_ok=True)
            else:
                if existing_manifest is not None or legacy is not None:
                    raise PublishError(f"目标缺失但存在无法迁移的发布元数据，拒绝发布: {target}")
                pending = {
                    "schema": PUBLISH_SCHEMA,
                    "schema_version": 1,
                    "state": "pending",
                    "role": "translation",
                    "source": str(source),
                    "target": str(target),
                    "previous": None,
                    "next": next_metadata,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }
                publish.mkdir(parents=True, exist_ok=True)
                self._write_manifest(manifest, pending)
                try:
                    self._create_exact_target(target, payload, publish / ".staging")
                    self._write_manifest(manifest, next_metadata)
                except Exception as exc:
                    raise PublishError(
                        f"首次字幕发布中断，已保留可恢复事务: {target}"
                    ) from exc
            return target

    def publish(
        self,
        artifact_path: Path | str,
        *,
        source_path: Path | str,
        target_path: Path | str,
        publish_dir: Path | str | None = None,
        task_id: str | None = None,
    ) -> Path:
        artifact = canonical_path(artifact_path)
        if not artifact.is_file():
            raise PublishError(f"待发布字幕不存在: {artifact}")
        try:
            payload = artifact.read_bytes()
        except OSError as exc:
            raise PublishError(f"无法读取待发布字幕: {artifact}") from exc
        selected_publish = Path(publish_dir) if publish_dir is not None else self.publish_dir
        if selected_publish is None:
            raise ValueError("publish_dir 是必需的")
        return self._publish_bytes(
            payload,
            source_path=source_path,
            target_path=target_path,
            publish_dir=selected_publish,
            task_id=task_id,
        )

    def publish_text(
        self,
        text: str,
        *,
        source_path: Path | str,
        target_path: Path | str,
        publish_dir: Path | str | None = None,
        task_id: str | None = None,
    ) -> Path:
        selected_publish = Path(publish_dir) if publish_dir is not None else self.publish_dir
        if selected_publish is None:
            raise ValueError("publish_dir 是必需的")
        return self._publish_bytes(
            str(text).encode("utf-8"),
            source_path=source_path,
            target_path=target_path,
            publish_dir=selected_publish,
            task_id=task_id,
        )


__all__ = [
    "OutputReservation",
    "OutputLayout",
    "FinalSubtitlePublisher",
    "PublishError",
    "build_output_layout",
    "canonical_path",
    "source_workspace_key",
    "reserve_output",
    "reserve_output_path",
    "reserve",
    "sidecar_path",
    "SCHEMA",
    "PUBLISH_SCHEMA",
    "TEMP_TREE_NAME",
]
