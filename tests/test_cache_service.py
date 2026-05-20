from __future__ import annotations

import json

from video_subtitle.services.cache_service import CheckpointStore, TranslationCache, apply_translations
from video_subtitle.domain.models import SubtitleSegment


def test_translation_cache_key_includes_glossary_and_model(tmp_path) -> None:
    cache = TranslationCache(tmp_path)

    key_a = cache.key("hello", "en", "zh", {"Alice": "爱丽丝"}, "model-a")
    key_b = cache.key("hello", "en", "zh", {"Alice": "艾丽丝"}, "model-a")
    key_c = cache.key("hello", "en", "zh", {"Alice": "爱丽丝"}, "model-b")

    assert key_a != key_b
    assert key_a != key_c

    cache.set(key_a, "hello", "你好", "en", "zh", "model-a")
    assert cache.get(key_a) == "你好"


def test_translation_cache_ignores_corrupt_entries(tmp_path) -> None:
    cache = TranslationCache(tmp_path)
    key = cache.key("broken", "en", "zh", None, "model")
    (cache.cache_dir / f"{key}.json").write_text("{", encoding="utf-8")

    assert cache.get(key) is None


def test_checkpoint_store_isolates_namespaces_and_clears_source(tmp_path) -> None:
    store = CheckpointStore(tmp_path)
    source = tmp_path / "movie_JP.srt"
    source.write_text("", encoding="utf-8")

    store.save(source, {1: "你好"}, namespace="prompt-v1")
    store.save(source, {1: "您好"}, namespace="prompt-v2")

    assert store.load(source, namespace="prompt-v1") == {1: "你好"}
    assert store.load(source, namespace="prompt-v2") == {1: "您好"}

    store.clear(source)

    assert store.load(source, namespace="prompt-v1") == {}
    assert store.load(source, namespace="prompt-v2") == {}


def test_checkpoint_clear_skips_unreadable_json(tmp_path) -> None:
    store = CheckpointStore(tmp_path)
    source = tmp_path / "movie.srt"
    source.write_text("", encoding="utf-8")
    store.save(source, {1: "你好"}, namespace="ok")
    broken = store.root / "broken.json"
    broken.write_text("{", encoding="utf-8")

    store.clear(source)

    assert broken.exists()
    assert store.load(source, namespace="ok") == {}


def test_apply_translations_keeps_existing_when_missing() -> None:
    segments = [
        SubtitleSegment(1, 0, 1, "hello", translation="旧译文"),
        SubtitleSegment(2, 1, 2, "world", translation="世界"),
    ]

    apply_translations(segments, {1: "你好"})

    assert segments[0].translation == "你好"
    assert segments[1].translation == "世界"
