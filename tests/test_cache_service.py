from __future__ import annotations

import json

from video_subtitle.services.cache_service import (
    CheckpointStore,
    TranslationCache,
    apply_translations,
    canonical_translation_identity,
    identity_namespace,
)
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

    cache.set(
        key_a,
        "hello",
        "您好",
        "en",
        "zh",
        "model-a",
        actual_provider="openai_compatible",
        actual_model="deepseek-v4-flash-20260717",
    )
    assert cache.get_entry(key_a) == {
        "translation": "您好",
        "actual_provider": "openai_compatible",
        "actual_model": "deepseek-v4-flash-20260717",
    }


def test_translation_cache_identity_includes_prompt_style_chain_and_target_without_key(tmp_path) -> None:
    cache = TranslationCache(tmp_path)
    chain = [{"provider": "openai", "model": "m", "api_key": "secret-a"}]
    base = cache.key(
        "hello", "en", "zh", {"Alice": "爱丽丝"}, "model-a",
        prompt="prompt-a", style="natural", provider_chain=chain,
        endpoint="https://example.test", strategy="strategy-a",
    )
    assert base != cache.key(
        "hello", "en", "zh", {"Alice": "爱丽丝"}, "model-a",
        prompt="prompt-b", style="natural", provider_chain=chain,
        endpoint="https://example.test", strategy="strategy-a",
    )
    assert base != cache.key(
        "hello", "en", "zh-tw", {"Alice": "爱丽丝"}, "model-a",
        prompt="prompt-a", style="natural", provider_chain=chain,
        endpoint="https://example.test", strategy="strategy-a",
    )
    assert base != cache.key(
        "hello", "en", "zh", {"Alice": "爱丽丝"}, "model-a",
        prompt="prompt-a", style="natural", provider_chain=[*chain, {"provider": "local_ct2"}],
        endpoint="https://example.test", strategy="strategy-a",
    )
    assert base == cache.key(
        "hello", "en", "zh", {"Alice": "爱丽丝"}, "model-a",
        prompt="prompt-a", style="natural",
        provider_chain=[{"provider": "openai", "model": "m", "api_key": "secret-b"}],
        endpoint="https://example.test", strategy="strategy-a",
    )


def test_checkpoint_identity_normalizes_glossary_and_excludes_api_key() -> None:
    identity_a = canonical_translation_identity(
        source_signature="segments-a",
        source_lang="en",
        target_lang="zh",
        glossary={"B": "二", "A": "一"},
        prompt="prompt",
        provider_chain=[{"provider": "openai", "api_key": "secret-a"}],
        strategy="strategy",
    )
    identity_b = canonical_translation_identity(
        source_signature="segments-a",
        source_lang="en",
        target_lang="zh",
        glossary={"A": "一", "B": "二"},
        prompt="prompt",
        provider_chain=[{"provider": "openai", "api_key": "secret-b"}],
        strategy="strategy",
    )

    assert identity_namespace(identity_a) == identity_namespace(identity_b)
    assert "secret-a" not in identity_namespace(identity_a)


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
    store.save(
        source,
        {1: "实际模型译文"},
        namespace="prompt-v3",
        actual_provider="openai_compatible",
        actual_model="deepseek-v4-flash-actual",
    )

    assert store.load(source, namespace="prompt-v1") == {1: "你好"}
    assert store.load(source, namespace="prompt-v2") == {1: "您好"}
    assert store.load_record(source, namespace="prompt-v3") == (
        {1: "实际模型译文"},
        "openai_compatible",
        "deepseek-v4-flash-actual",
    )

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
