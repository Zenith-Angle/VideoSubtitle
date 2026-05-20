from __future__ import annotations

import pytest

from video_subtitle.domain.models import SubtitleSegment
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


def test_validator_falls_back_to_source_for_empty_translation(config_manager) -> None:
    service = TranslationService(config_manager)
    batch = [SubtitleSegment(1, 0, 1, "原文")]
    raw = type("Raw", (), {"translations": [""]})()

    assert service._validate_and_align(batch, raw) == {1: "原文"}


def test_client_model_namespace_includes_segment_signature(config_manager) -> None:
    service = TranslationService(config_manager)
    options = service._options()
    client = type("Client", (), {"clients": []})()

    first = service._client_model(client, options, [SubtitleSegment(1, 0, 1, "A")])
    second = service._client_model(client, options, [SubtitleSegment(1, 0, 1, "B")])

    assert first != second
    assert "segments=" in first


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
