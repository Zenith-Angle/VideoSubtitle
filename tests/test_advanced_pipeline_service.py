from __future__ import annotations

import json

import pytest

from video_subtitle.domain.models import SubtitleSegment
from video_subtitle.infra.completion_clients import CompletionResponse
from video_subtitle.infra.errors import TranslationInterrupted
from video_subtitle.services.advanced_pipeline_service import (
    AdvancedInputTrack,
    AdvancedPipelineConfig,
    AdvancedPipelineService,
    document_from_segments,
    parse_document_text,
)


class CompletionSequence:
    name = "fake-deepseek"

    def __init__(self, payloads):
        self.payloads = iter(payloads)
        self.calls = []

    def complete(self, prompt, **kwargs):
        self.calls.append((prompt, kwargs))
        payload = next(self.payloads)
        return CompletionResponse(
            json.dumps(payload, ensure_ascii=False),
            "deepseek",
            "deepseek-v4-flash",
            {"usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}},
            "stop",
        )


def _tracks():
    return [
        AdvancedInputTrack(
            track_id=f"track-{index}",
            preset=f"preset-{index}",
            provider="local-asr",
            model=f"model-{index}",
            language="ja",
            document=document_from_segments(
                [SubtitleSegment(1, 0, index, f"原文 {index}", language="ja")]
            ),
        )
        for index in (1, 2, 3)
    ]


def test_two_whole_document_calls_pass_complete_json_and_jav_prompt():
    completion = CompletionSequence(
        [
            {
                "schema_version": "advanced-subtitle-v1",
                "cues": [
                    {"id": "changed", "start_ms": 9000, "end_ms": 10000, "text": "校正二"},
                    {"start_ms": 100, "end_ms": 800, "text": "校正一"},
                ],
            },
            {
                "schema_version": "advanced-subtitle-v1",
                "cues": [
                    {"id": 99, "start_ms": 200, "end_ms": 1200, "text": "完整译文"},
                ],
            },
        ]
    )
    service = AdvancedPipelineService(
        {},
        AdvancedPipelineConfig(correction_prompt="用户校正提示", translation_prompt="用户翻译提示"),
        completion,
    )

    corrected = service.correct(
        _tracks(),
        language="ja",
        content_profile="jav",
        glossary={"用语": "译法"},
    )
    translated = service.translate(
        corrected.document,
        content_profile="jav",
        glossary={"用语": "译法"},
    )

    assert len(completion.calls) == 2
    first_payload = json.loads(completion.calls[0][0])
    second_payload = json.loads(completion.calls[1][0])
    assert len(first_payload["tracks"]) == 3
    assert [len(track["document"]["cues"]) for track in first_payload["tracks"]] == [1, 1, 1]
    assert second_payload["source_stage"] == "source"
    assert second_payload["source_document"] == corrected.document
    assert "adult-video dialogue" in completion.calls[0][1]["system_prompt"]
    assert "JAV 成人内容翻译规则" in completion.calls[1][1]["system_prompt"]
    assert "用户校正提示" in completion.calls[0][1]["system_prompt"]
    assert "用户翻译提示" in completion.calls[1][1]["system_prompt"]
    for _, options in completion.calls:
        assert options["response_format"] == {"type": "json_object"}
        assert options["max_tokens"] == 262_144
        assert options["timeout"] == 900.0
        assert options["thinking"] == "enabled"
        assert options["reasoning_effort"] == "max"

    # The model may change cue count, IDs, times, and order. Local code only
    # normalizes IDs by returned array order for deterministic SRT numbering.
    assert [cue["id"] for cue in corrected.document["cues"]] == [1, 2]
    assert [cue["start_ms"] for cue in corrected.document["cues"]] == [9000, 100]
    assert len(translated.segments) == 1
    assert translated.segments[0].text == "完整译文"


@pytest.mark.parametrize(
    "payload",
    [
        "not json",
        json.dumps({"schema_version": "wrong", "cues": []}),
        json.dumps(
            {
                "schema_version": "advanced-subtitle-v1",
                "cues": [{"start_ms": True, "end_ms": 2, "text": "x"}],
            }
        ),
        json.dumps(
            {
                "schema_version": "advanced-subtitle-v1",
                "cues": [{"start_ms": 2, "end_ms": 2, "text": "x"}],
            }
        ),
    ],
)
def test_invalid_model_json_fails_without_semantic_fallback(payload):
    with pytest.raises(ValueError):
        parse_document_text(payload, language="ja")


def test_cancel_before_translation_prevents_second_completion():
    completion = CompletionSequence(
        [
            {
                "schema_version": "advanced-subtitle-v1",
                "cues": [{"start_ms": 0, "end_ms": 1000, "text": "校正"}],
            }
        ]
    )
    service = AdvancedPipelineService({}, None, completion)
    corrected = service.correct(_tracks(), language="ja", content_profile="jav")

    with pytest.raises(TranslationInterrupted):
        service.translate(
            corrected.document,
            content_profile="jav",
            check_interrupt=lambda: (_ for _ in ()).throw(TranslationInterrupted("任务已取消")),
        )

    assert len(completion.calls) == 1


def test_existing_completion_chain_takes_priority_over_legacy_profile_id(monkeypatch):
    captured = {}
    completion = CompletionSequence([])

    def fake_build(config, warnings):
        captured.update(config)
        return completion

    monkeypatch.setattr(
        "video_subtitle.services.advanced_pipeline_service.build_completion_client",
        fake_build,
    )

    AdvancedPipelineService(
        {"llm": {"fallback_chain": ["wrong"], "profiles": {"custom": {"model": "m"}}}},
        {"profile_id": "custom"},
    )

    assert captured["llm"]["fallback_chain"] == ["wrong"]


def test_profile_id_is_used_when_completion_chain_is_empty(monkeypatch):
    captured = {}

    def fake_build(config, warnings):
        captured.update(config)
        return CompletionSequence([])

    monkeypatch.setattr(
        "video_subtitle.services.advanced_pipeline_service.build_completion_client",
        fake_build,
    )

    AdvancedPipelineService(
        {"llm": {"fallback_chain": [], "profiles": {"custom": {"model": "m"}}}},
        {"profile_id": "custom"},
    )

    assert captured["llm"]["fallback_chain"] == ["custom"]


def test_basic_translation_uses_source_document_without_jav_tag_prompt():
    completion = CompletionSequence(
        [
            {
                "schema_version": "advanced-subtitle-v1",
                "cues": [{"start_ms": 0, "end_ms": 1000, "text": "译文"}],
            }
        ]
    )
    service = AdvancedPipelineService({}, None, completion)
    source = document_from_segments([SubtitleSegment(1, 0, 1, "hello", "en")])

    service.translate(source, content_profile="general", source_stage="basic")

    payload = json.loads(completion.calls[0][0])
    assert payload["source_stage"] == "basic"
    assert payload["source_document"] == source
    assert "JAV 成人内容翻译规则" not in completion.calls[0][1]["system_prompt"]
