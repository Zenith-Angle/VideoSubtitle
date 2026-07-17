from __future__ import annotations

import pytest

from video_subtitle.domain.models import SubtitleSegment
from video_subtitle.infra.models import TranslationResponse
from video_subtitle.infra.translation_clients import OllamaClient, OllamaClientConfig, SAKURA_SYSTEM_PROMPT
from video_subtitle.services.translation_service import TranslationService


class DummyCallbacks:
    def __init__(self) -> None:
        self.stopped = False
        self.paused = False
        self.completed = {}

    def on_stage(self, stage, detail="") -> None:
        pass

    def on_progress(self, overall, stage_pct, detail, extra=None) -> None:
        pass

    def on_error(self, message) -> None:
        pass

    def should_stop(self) -> bool:
        return self.stopped

    def should_pause(self) -> bool:
        return self.paused

    def on_batch_complete(self, result_map) -> None:
        self.completed.update(result_map)


def test_markdown_validator_allows_dialogue_dash(config_manager) -> None:
    service = TranslationService(config_manager)
    batch = [SubtitleSegment(1, 0, 1, "x")]
    raw = type("Raw", (), {"translations": ["- 没有什么."]})()
    assert service._validate_and_align(batch, raw) == {1: "- 没有什么."}


def test_markdown_validator_rejects_numbered_list(config_manager) -> None:
    service = TranslationService(config_manager)
    batch = [SubtitleSegment(1, 0, 1, "x")]
    raw = type("Raw", (), {"translations": ["1. 项目"]})()
    with pytest.raises(ValueError):
        service._validate_and_align(batch, raw)


def test_validator_allows_small_japanese_kana_residue(config_manager) -> None:
    service = TranslationService(config_manager)
    batch = [SubtitleSegment(1, 0, 1, "ゆうださん")]
    raw = type("Raw", (), {"translations": ["镜头那边的ゆうだ"]})()
    assert service._validate_and_align(batch, raw) == {1: "镜头那边的ゆうだ"}


def test_validator_rejects_large_japanese_kana_residue(config_manager) -> None:
    service = TranslationService(config_manager)
    batch = [SubtitleSegment(1, 0, 1, "ゆうださん")]
    raw = type("Raw", (), {"translations": ["ゆうださんはまだここにいます"]})()
    assert service._validate_and_align(batch, raw) == {1: "ゆうださんはまだここにいます"}


def test_validator_rejects_empty_translation_without_source_fallback(config_manager) -> None:
    service = TranslationService(config_manager)
    batch = [SubtitleSegment(1, 0, 1, "原文")]
    raw = type("Raw", (), {"translations": [""]})()

    with pytest.raises(ValueError, match="译文为空"):
        service._validate_and_align(batch, raw)


def test_client_model_namespace_includes_segment_signature(config_manager) -> None:
    service = TranslationService(config_manager)
    options = service._options()
    client = type("Client", (), {"clients": []})()

    first = service._client_model(client, options, [SubtitleSegment(1, 0, 1, "A")])
    second = service._client_model(client, options, [SubtitleSegment(1, 0, 1, "B")])

    assert first != second
    assert "segments=" in first


def test_client_model_identity_tracks_semantics_without_api_key(config_manager) -> None:
    service = TranslationService(config_manager)
    options = service._options()
    segment = [SubtitleSegment(1, 0, 1, "A")]

    class Config:
        model = "model-a"
        base_url = "https://example.test"
        system_prompt = "prompt-a"
        api_key = "secret-a"

    item = type("Client", (), {"name": "openai", "config": Config()})()
    client = type("Client", (), {"clients": [item]})()

    first = service._client_model(
        client, options, segment, source_lang="en", glossary={"A": "甲"}
    )
    item.config.api_key = "secret-b"
    same_without_key = service._client_model(
        client, options, segment, source_lang="en", glossary={"A": "甲"}
    )
    changed = service._client_model(
        client, options, segment, source_lang="en", target_language="zh-tw", glossary={"A": "甲"}
    )

    assert first == same_without_key
    assert first != changed
    assert "secret-a" not in first


def test_client_model_identity_uses_effective_sakura_prompt(config_manager) -> None:
    service = TranslationService(config_manager)
    client = type(
        "Client",
        (),
        {"clients": [OllamaClient(OllamaClientConfig(model="sakura", prompt_format="sakura"))]},
    )()

    identity = service._client_model(
        client,
        service._options(),
        [SubtitleSegment(1, 0, 1, "A")],
        source_lang="ja",
    )

    assert SAKURA_SYSTEM_PROMPT in identity


def test_build_batches_can_keep_whole_file_when_char_limit_disabled(config_manager) -> None:
    service = TranslationService(config_manager)
    segments = [
        SubtitleSegment(index=i, start=0, end=1, text="长字幕" * 200)
        for i in range(1, 6)
    ]
    options = service._options()
    options.batch_size = 0
    options.max_batch_chars = 0

    assert service._build_batches(segments, options) == [segments]


def test_build_batches_split_scenes_at_configured_gap(config_manager) -> None:
    service = TranslationService(config_manager)
    segments = [
        SubtitleSegment(10, 0.0, 1.0, "a"),
        SubtitleSegment(20, 2.0, 3.0, "b"),
        SubtitleSegment(30, 32.999, 34.0, "c"),
        SubtitleSegment(40, 64.0, 65.0, "d"),
    ]
    options = service._options()
    options.batch_size = 0
    options.scene_gap_seconds = 30.0

    batches = service._build_batches(segments, options)

    assert [[item.index for item in batch] for batch in batches] == [[10, 20, 30], [40]]


def test_build_context_stays_in_scene_and_handles_nonsequential_ids(config_manager) -> None:
    service = TranslationService(config_manager)
    segments = [
        SubtitleSegment(10, 0.0, 1.0, "a"),
        SubtitleSegment(20, 2.0, 3.0, "b"),
        SubtitleSegment(30, 33.0, 34.0, "c"),
        SubtitleSegment(40, 35.0, 36.0, "d"),
    ]
    options = service._options()
    options.context_strategy = "partial"
    options.context_before = 3
    options.context_after = 3
    options.scene_gap_seconds = 30.0

    left = service._build_context([segments[1]], segments, options)
    right = service._build_context([segments[2]], segments, options)

    assert left == [{"id": 10, "text": "a"}]
    assert right == [{"id": 40, "text": "d"}]


def test_build_batches_uses_large_batches_without_char_limit(config_manager) -> None:
    service = TranslationService(config_manager)
    segments = [
        SubtitleSegment(index=i, start=0, end=1, text="长字幕" * 200)
        for i in range(1, 601)
    ]
    options = service._options()
    options.batch_size = 512
    options.max_batch_chars = 0

    batches = service._build_batches(segments, options)

    assert [len(batch) for batch in batches] == [512, 88]


def test_build_batches_respects_explicit_char_limit(config_manager) -> None:
    service = TranslationService(config_manager)
    segments = [
        SubtitleSegment(index=i, start=0, end=1, text="长字幕" * 200)
        for i in range(1, 6)
    ]
    options = service._options()
    options.batch_size = 0
    options.max_batch_chars = 1000

    batches = service._build_batches(segments, options)

    assert len(batches) > 1
    assert [segment.index for batch in batches for segment in batch] == [1, 2, 3, 4, 5]


def test_translation_records_actual_provider_and_rejects_mixed_fallbacks(config_manager) -> None:
    service = TranslationService(config_manager)
    batch = [SubtitleSegment(1, 0, 1, "source")]
    callbacks = DummyCallbacks()

    class Client:
        provider = "local_ct2"
        model = "nllb"

        def translate_batch(self, request, check_interrupt=None):
            return TranslationResponse(["translated"], provider=self.provider, model=self.model)

    client = Client()
    result = service._translate_batch_with_retry(
        client,
        batch,
        batch,
        None,
        service._options(),
        callbacks,
        "ja",
        "zh",
    )

    assert result == {1: "translated"}
    assert service.last_provider == "local_ct2"
    assert service.last_model == "nllb"
    assert service.selected_model == "nllb"

    client.provider = "openai-completions"
    client.model = "deepseek"
    with pytest.raises(RuntimeError, match="翻译 provider 在同一任务中发生切换"):
        service._translate_batch_with_retry(
            client,
            batch,
            batch,
            None,
            service._options(),
            callbacks,
            "ja",
            "zh",
        )


def test_cached_actual_model_identity_is_enforced(config_manager) -> None:
    service = TranslationService(config_manager)

    service._adopt_provider_identity("openai-compatible", "deepseek-v4-flash-a")
    service._adopt_provider_identity("openai-compatible", "deepseek-v4-flash-a")

    with pytest.raises(RuntimeError, match="翻译 provider 在同一任务中发生切换"):
        service._adopt_provider_identity("openai-compatible", "deepseek-v4-flash-b")
