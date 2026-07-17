from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from collections.abc import Mapping, Sequence
from typing import Any

from video_subtitle.domain.models import SubtitleSegment
from video_subtitle.utils.file_utils import atomic_write_text


TRANSLATION_IDENTITY_VERSION = "translation-identity-v3"
_SENSITIVE_IDENTITY_KEYS = {
    "api_key",
    "apikey",
    "key",
    "token",
    "secret",
    "password",
}


def _normalize_identity_value(value: Any) -> Any:
    """将身份字段转为稳定 JSON 值。"""

    if isinstance(value, Mapping):
        return {
            str(key): _normalize_identity_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_normalize_identity_value(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _strip_sensitive_fields(value: Any) -> Any:
    """仅对 provider 配置摘要移除凭据字段，保留 glossary 中名为 key 的术语。"""

    if isinstance(value, Mapping):
        return {
            str(key): _strip_sensitive_fields(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
            if str(key).lower() not in _SENSITIVE_IDENTITY_KEYS
        }
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_strip_sensitive_fields(item) for item in value]
    if isinstance(value, str):
        return re.sub(
            r"(?i)([?&](?:api[-_]?key|key|token|secret|password)=)[^&\s]+",
            r"\1<redacted>",
            value,
        )
    return value


def normalize_glossary(glossary: Mapping[str, str] | None) -> dict[str, str]:
    """按键排序并转成字符串，避免 glossary 插入顺序影响身份。"""

    if not glossary:
        return {}
    return {
        str(key): str(value)
        for key, value in sorted(glossary.items(), key=lambda pair: str(pair[0]))
    }


def canonical_translation_identity(
    *,
    source_signature: str,
    source_lang: str,
    target_lang: str,
    glossary: Mapping[str, str] | None,
    prompt: str = "",
    style: str = "",
    provider_chain: Sequence[Any] | None = None,
    endpoint: str = "",
    model: str = "",
    strategy: str = "",
) -> dict[str, Any]:
    """构造 checkpoint 与逐片段缓存共用的语义身份。"""

    return _normalize_identity_value(
        {
            "identity_version": TRANSLATION_IDENTITY_VERSION,
            "source_signature": str(source_signature),
            "source_lang": str(source_lang),
            "target_lang": str(target_lang),
            "glossary": normalize_glossary(glossary),
            "prompt": str(prompt),
            "style": str(style),
            "provider_chain": _strip_sensitive_fields(list(provider_chain or [])),
            "endpoint": _strip_sensitive_fields(str(endpoint)),
            "model": str(model),
            "strategy": str(strategy),
        }
    )


def identity_namespace(identity: Mapping[str, Any]) -> str:
    """将身份编码为可存入 checkpoint namespace 的确定性字符串。"""

    return json.dumps(_normalize_identity_value(identity), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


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
        *,
        prompt: str = "",
        style: str = "",
        provider_chain: Sequence[Any] | None = None,
        endpoint: str = "",
        strategy: str = "",
        source_signature: str | None = None,
    ) -> str:
        signature = source_signature or hashlib.sha256(source.encode("utf-8")).hexdigest()
        payload = canonical_translation_identity(
            source_signature=signature,
            source_lang=source_lang,
            target_lang=target_lang,
            glossary=glossary,
            prompt=prompt,
            style=style,
            provider_chain=provider_chain,
            endpoint=endpoint,
            model=model,
            strategy=strategy,
        )
        return hashlib.sha256(identity_namespace(payload).encode("utf-8")).hexdigest()

    def get(self, key: str) -> str | None:
        entry = self.get_entry(key)
        return str(entry["translation"]) if entry is not None else None

    def get_entry(self, key: str) -> dict[str, str] | None:
        path = self.cache_dir / f"{key}.json"
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            translation = payload.get("translation", payload.get("zh"))
            if not isinstance(translation, str) or not translation.strip():
                return None
            return {
                "translation": translation,
                "actual_provider": str(payload.get("actual_provider") or ""),
                "actual_model": str(payload.get("actual_model") or ""),
            }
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
        *,
        prompt: str = "",
        style: str = "",
        provider_chain: Sequence[Any] | None = None,
        endpoint: str = "",
        strategy: str = "",
        source_signature: str | None = None,
        actual_provider: str = "",
        actual_model: str = "",
    ) -> None:
        path = self.cache_dir / f"{key}.json"
        atomic_write_text(
            path,
            json.dumps(
                {
                    "source": source,
                    "translation": zh,
                    "source_lang": source_lang,
                    "target_lang": target_lang,
                    "model": model,
                    "actual_provider": actual_provider,
                    "actual_model": actual_model,
                    "identity_version": TRANSLATION_IDENTITY_VERSION,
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
        translations, _, _ = self.load_record(source_path, namespace)
        return translations

    def load_record(
        self,
        source_path: Path,
        namespace: str = "",
    ) -> tuple[dict[int, str], str, str]:
        path = self.path_for(source_path, namespace)
        if not path.exists():
            return {}, "", ""
        data = json.loads(path.read_text(encoding="utf-8"))
        return (
            {int(k): str(v) for k, v in data.get("partial_translations", {}).items()},
            str(data.get("actual_provider") or ""),
            str(data.get("actual_model") or ""),
        )

    def save(
        self,
        source_path: Path,
        translations: dict[int, str],
        namespace: str = "",
        *,
        actual_provider: str = "",
        actual_model: str = "",
    ) -> None:
        path = self.path_for(source_path, namespace)
        atomic_write_text(
            path,
            json.dumps(
                {
                    "source_path": str(source_path),
                    "namespace": namespace,
                    "actual_provider": actual_provider,
                    "actual_model": actual_model,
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
