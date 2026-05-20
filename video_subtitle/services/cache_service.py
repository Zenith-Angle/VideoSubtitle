from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from video_subtitle.domain.models import SubtitleSegment
from video_subtitle.utils.file_utils import atomic_write_text


class TranslationCache:
    def __init__(self, cache_dir: Path):
        self.cache_dir = cache_dir / "translations"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key(
        source: str,
        source_lang: str,
        target_lang: str,
        glossary: dict[str, str] | None,
        model: str,
    ) -> str:
        payload = json.dumps(
            {
                "source": source,
                "source_lang": source_lang,
                "target_lang": target_lang,
                "glossary": glossary or {},
                "model": model,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str) -> str | None:
        path = self.cache_dir / f"{key}.json"
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8")).get("zh")
        except Exception:
            return None

    def set(
        self,
        key: str,
        source: str,
        zh: str,
        source_lang: str,
        target_lang: str,
        model: str,
    ) -> None:
        path = self.cache_dir / f"{key}.json"
        atomic_write_text(
            path,
            json.dumps(
                {
                    "source": source,
                    "zh": zh,
                    "source_lang": source_lang,
                    "target_lang": target_lang,
                    "model": model,
                },
                ensure_ascii=False,
                indent=2,
            ),
        )


class CheckpointStore:
    def __init__(self, cache_dir: Path):
        self.root = cache_dir / "checkpoints"
        self.root.mkdir(parents=True, exist_ok=True)

    def path_for(self, source_path: Path, namespace: str = "") -> Path:
        """按源文件和翻译策略隔离 checkpoint，避免旧 prompt/批次结果污染新任务。"""
        payload = json.dumps(
            {
                "source_path": str(source_path.resolve()),
                "namespace": namespace,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        key = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        return self.root / f"{key}.json"

    def load(self, source_path: Path, namespace: str = "") -> dict[int, str]:
        path = self.path_for(source_path, namespace)
        if not path.exists():
            return {}
        data = json.loads(path.read_text(encoding="utf-8"))
        return {int(k): str(v) for k, v in data.get("partial_translations", {}).items()}

    def save(self, source_path: Path, translations: dict[int, str], namespace: str = "") -> None:
        path = self.path_for(source_path, namespace)
        atomic_write_text(
            path,
            json.dumps(
                {
                    "source_path": str(source_path),
                    "namespace": namespace,
                    "partial_translations": {
                        str(k): v for k, v in sorted(translations.items())
                    },
                },
                ensure_ascii=False,
                indent=2,
            ),
        )

    def clear(self, source_path: Path) -> None:
        prefix = str(source_path.resolve())
        for path in self.root.glob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if str(Path(data.get("source_path", "")).resolve()) == prefix:
                path.unlink(missing_ok=True)


def apply_translations(
    segments: list[SubtitleSegment],
    translations: dict[int, str],
) -> list[SubtitleSegment]:
    for segment in segments:
        segment.translation = translations.get(segment.index, segment.translation)
    return segments
