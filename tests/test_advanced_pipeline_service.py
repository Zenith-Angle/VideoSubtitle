from __future__ import annotations

import json

import pytest

from video_subtitle.domain.models import SubtitleSegment
from video_subtitle.infra.completion_clients import CompletionResponse
from video_subtitle.infra.completion_clients import CompletionValidationError
from video_subtitle.infra.errors import TranslationInterrupted
from video_subtitle.infra.errors import ProviderUnavailableError
from video_subtitle.services.advanced_pipeline_service import (
    AdvancedInputTrack,
    AdvancedPipelineConfig,
    AdvancedPipelineService,
    document_from_segments,
    document_json,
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


def test_document_json_uses_compact_machine_storage():
    document = document_from_segments([SubtitleSegment(1, 0, 1, "原文", "ja")])

    serialized = document_json(document)

    assert serialized.endswith("\n")
    assert '\n  "' not in serialized
    assert len(serialized) < 120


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
        assert options["max_tokens"] is None
        assert options["timeout"] is None
        assert options["thinking"] is None
        assert options["reasoning_effort"] is None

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


class ChunkEchoCompletion:
    name = "chunk-echo"

    def __init__(self, mutate=None, *, list_root=False):
        self.calls = []
        self.mutate = mutate
        self.list_root = list_root

    def complete(self, prompt, **kwargs):
        self.calls.append((prompt, kwargs))
        payload = json.loads(prompt)
        cues = [
            dict(dict(zip(payload["cue_columns"], row, strict=True)), text=f"译文 {row[0]}")
            for row in payload["core_cues"]
        ]
        if self.mutate:
            cues = self.mutate(cues)
        # Real OpenAI-compatible providers may omit the redundant schema field.
        output = cues if self.list_root else {"cues": cues}
        return CompletionResponse(json.dumps(output, ensure_ascii=False), "remote", "model", {}, "stop")


def _profile_config(*, max_cues=2, max_chars=100_000, max_output_tokens=1024):
    return {
        "llm": {
            "fallback_chain": ["remote"],
            "profiles": {
                "remote": {
                    "provider": "openai-completions",
                    "max_cues_per_request": max_cues,
                    "max_request_chars": max_chars,
                    "max_output_tokens": max_output_tokens,
                }
            },
        }
    }


def test_chunked_translation_preserves_manifest_and_uses_read_only_context():
    completion = ChunkEchoCompletion()
    service = AdvancedPipelineService(_profile_config(), None, completion)
    source = document_from_segments(
        [SubtitleSegment(index, index, index + 0.8, f"原文 {index}", "ja") for index in range(1, 6)]
    )

    result = service.translate(source, content_profile="jav", source_stage="basic")

    assert result.completion_requests == 3
    assert result.provider_attempts == 3
    assert [cue["id"] for cue in result.document["cues"]] == [1, 2, 3, 4, 5]
    assert [cue["start_ms"] for cue in result.document["cues"]] == [1000, 2000, 3000, 4000, 5000]
    assert len(completion.calls) == 3
    for index, (prompt, options) in enumerate(completion.calls, start=1):
        payload = json.loads(prompt)
        assert payload["chunk"]["index"] == index
        assert payload["chunk"]["count"] == 3
        assert payload["cue_columns"] == ["id", "start_ms", "end_ms", "text"]
        assert len(payload["core_cues"]) <= 2
        assert "core_document" not in payload
        assert len(payload["context_before"]) <= 3
        assert len(payload["context_after"]) <= 3
        assert "only the text field" in options["system_prompt"]
        assert options["thinking"] is None
        assert options["reasoning_effort"] is None
        assert options["max_tokens"] is None


def test_chunked_translation_accepts_a_bare_cues_array_after_manifest_validation():
    service = AdvancedPipelineService(_profile_config(), None, ChunkEchoCompletion(list_root=True))
    source = document_from_segments(
        [SubtitleSegment(index, index, index + 0.8, f"原文 {index}", "ja") for index in range(1, 3)]
    )

    result = service.translate(source, content_profile="jav", source_stage="basic")

    assert [cue["id"] for cue in result.document["cues"]] == [1, 2]


def test_chunked_translation_accepts_compact_text_array_response():
    class TextArrayCompletion:
        name = "text-array"

        def complete(self, prompt, **kwargs):
            payload = json.loads(prompt)
            return CompletionResponse(
                json.dumps({"texts": [f"译文 {row[0]}" for row in payload["core_cues"]]}, ensure_ascii=False),
                "remote",
                "model",
                {},
                "stop",
            )

    service = AdvancedPipelineService(_profile_config(), None, TextArrayCompletion())
    source = document_from_segments(
        [SubtitleSegment(index, index, index + 0.8, f"原文 {index}", "ja") for index in range(1, 3)]
    )

    result = service.translate(source, content_profile="jav", source_stage="basic")

    assert [cue["text"] for cue in result.document["cues"]] == ["译文 1", "译文 2"]


def test_translation_repairs_remaining_kana_without_changing_manifest():
    class ResidualRepairCompletion:
        name = "residual-repair"

        def __init__(self):
            self.calls = []

        def complete(self, prompt, **kwargs):
            payload = json.loads(prompt)
            self.calls.append(payload)
            texts = ["中文。", "う。"] if payload["source_stage"] == "basic" else ["嗯。"]
            return CompletionResponse(
                json.dumps({"texts": texts}, ensure_ascii=False),
                "remote",
                "model",
                {},
                "stop",
            )

    completion = ResidualRepairCompletion()
    service = AdvancedPipelineService(_profile_config(), None, completion)
    source = document_from_segments(
        [SubtitleSegment(index, index, index + 0.8, f"原文 {index}", "ja") for index in range(1, 3)]
    )

    result = service.translate(source, content_profile="jav", source_stage="basic")

    assert [cue["text"] for cue in result.document["cues"]] == ["中文。", "嗯。"]
    assert [(cue["id"], cue["start_ms"], cue["end_ms"]) for cue in result.document["cues"]] == [
        (1, 1000, 1800),
        (2, 2000, 2800),
    ]
    assert result.completion_requests == 2
    assert [payload["source_stage"] for payload in completion.calls] == ["basic", "residual_repair"]


@pytest.mark.parametrize(
    "message",
    [
        "模型返回的 texts 数量与当前字幕块不一致",
        "模型返回的 cues 数量与当前字幕块不一致",
        "模型返回的内容不是有效 JSON",
    ],
)
def test_structural_completion_failures_are_safe_to_retry_with_smaller_chunks(message):
    assert AdvancedPipelineService._should_split_provider_failure(ProviderUnavailableError(message))


@pytest.mark.parametrize(
    "mutate",
    [
        lambda cues: [cues[0], dict(cues[1], id=cues[0]["id"])],
        lambda cues: list(reversed(cues)),
        lambda cues: [dict(cue, start_ms=cue["start_ms"] + 1) for cue in cues],
        lambda cues: cues[:-1],
    ],
)
def test_chunked_translation_rejects_manifest_changes_before_local_renumbering(mutate):
    service = AdvancedPipelineService(_profile_config(), None, ChunkEchoCompletion(mutate))
    source = document_from_segments(
        [SubtitleSegment(index, index, index + 0.8, f"原文 {index}", "ja") for index in range(1, 3)]
    )

    with pytest.raises(CompletionValidationError):
        service.translate(source, content_profile="jav", source_stage="basic")


def test_translation_character_budget_counts_system_prompt_and_glossary():
    completion = ChunkEchoCompletion()
    service = AdvancedPipelineService(_profile_config(max_cues=5, max_chars=4_096), None, completion)
    source = document_from_segments(
        [SubtitleSegment(index, index, index + 0.8, f"原文 {index}", "ja") for index in range(1, 6)]
    )

    result = service.translate(
        source,
        content_profile="jav",
        source_stage="basic",
        glossary={"术语": "译法" * 1_400},
    )

    assert result.completion_requests > 1
    assert all(len(prompt) + len(options["system_prompt"]) <= 4_096 for prompt, options in completion.calls)


def test_translation_splits_a_single_cue_over_character_limit():
    completion = ChunkEchoCompletion()
    service = AdvancedPipelineService(_profile_config(max_cues=1, max_chars=4_096), None, completion)
    source = document_from_segments([SubtitleSegment(1, 0, 10, "原文" * 3_000, "ja")])

    result = service.translate(source, content_profile="jav", source_stage="basic")

    assert result.completion_requests > 1
    assert len(result.document["cues"]) > 1
    assert all(len(prompt) + len(options["system_prompt"]) <= 4_096 for prompt, options in completion.calls)


class CorrectionChunkEchoCompletion:
    name = "correction-chunk-echo"

    def __init__(self):
        self.calls = []

    def complete(self, prompt, **kwargs):
        self.calls.append((prompt, kwargs))
        payload = json.loads(prompt)
        cues = [
            dict(zip(payload["cue_columns"], row, strict=True))
            for row in payload["output_cues"]
        ]
        return CompletionResponse(
            json.dumps({"schema_version": "advanced-subtitle-v1", "cues": cues}, ensure_ascii=False),
            "remote",
            "model",
            {},
            "stop",
        )


def test_advanced_correction_chunks_oversized_three_track_document():
    completion = CorrectionChunkEchoCompletion()
    service = AdvancedPipelineService(_profile_config(max_cues=50, max_chars=4_096), None, completion)
    oversized = document_from_segments(
        [SubtitleSegment(index, index, index + 0.8, f"原文 {index} " + "長" * 500, "ja") for index in range(1, 10)]
    )
    tracks = [
        AdvancedInputTrack(f"track-{index}", f"preset-{index}", "asr", "model", "ja", oversized)
        for index in range(1, 4)
    ]

    result = service.correct(tracks, language="ja", content_profile="jav")

    assert result.completion_requests > 1
    assert [cue["id"] for cue in result.document["cues"]] == list(
        range(1, len(result.document["cues"]) + 1)
    )
    assert all(
        len(prompt) + len(options["system_prompt"]) <= 4_096
        for prompt, options in completion.calls
    )
    assert all(json.loads(prompt)["task"] == "subtitle_correction_chunk" for prompt, _ in completion.calls)
    first_track = json.loads(completion.calls[0][0])["core_tracks"][0]
    assert first_track["cue_columns"] == ["id", "start_ms", "end_ms", "text"]
    assert "core_cues" in first_track
    assert "document" not in first_track


def test_configured_correction_uses_strict_chunk_contract_for_small_documents():
    completion = CorrectionChunkEchoCompletion()
    service = AdvancedPipelineService(
        _profile_config(max_cues=50, max_chars=100_000, max_output_tokens=65_536),
        None,
        completion,
    )

    result = service.correct(_tracks(), language="ja", content_profile="general")

    assert result.completion_requests == 1
    assert [json.loads(prompt)["task"] for prompt, _ in completion.calls] == [
        "subtitle_correction_chunk"
    ]
    assert len(result.document["cues"]) == 1


def test_chunked_correction_rejects_output_manifest_changes():
    class MutatingCorrection(CorrectionChunkEchoCompletion):
        def complete(self, prompt, **kwargs):
            self.calls.append((prompt, kwargs))
            payload = json.loads(prompt)
            cues = [
                dict(zip(payload["cue_columns"], row, strict=True))
                for row in payload["output_cues"]
            ]
            cues[0]["start_ms"] += 1
            return CompletionResponse(
                json.dumps({"schema_version": "advanced-subtitle-v1", "cues": cues}, ensure_ascii=False),
                "remote",
                "model",
                {},
                "stop",
            )

    service = AdvancedPipelineService(
        _profile_config(max_cues=2, max_chars=100_000, max_output_tokens=512),
        None,
        MutatingCorrection(),
    )
    document = document_from_segments(
        [SubtitleSegment(index, index, index + 0.8, f"原文 {index}", "ja") for index in range(1, 6)]
    )
    tracks = [
        AdvancedInputTrack(f"track-{index}", f"preset-{index}", "asr", "model", "ja", document)
        for index in range(1, 4)
    ]

    with pytest.raises(CompletionValidationError):
        service.correct(tracks, language="ja", content_profile="general")


def test_chunked_correction_accepts_compact_text_array_response():
    class TextArrayCorrection:
        name = "text-array-correction"

        def complete(self, prompt, **kwargs):
            payload = json.loads(prompt)
            return CompletionResponse(
                json.dumps({"texts": [f"校正 {row[0]}" for row in payload["output_cues"]]}, ensure_ascii=False),
                "remote",
                "model",
                {},
                "stop",
            )

    service = AdvancedPipelineService(
        _profile_config(max_cues=2, max_chars=100_000, max_output_tokens=512),
        None,
        TextArrayCorrection(),
    )
    document = document_from_segments(
        [SubtitleSegment(index, index, index + 0.8, f"原文 {index}", "ja") for index in range(1, 6)]
    )
    tracks = [
        AdvancedInputTrack(f"track-{index}", f"preset-{index}", "asr", "model", "ja", document)
        for index in range(1, 4)
    ]

    result = service.correct(tracks, language="ja", content_profile="general")

    assert [cue["text"] for cue in result.document["cues"]] == [
        "校正 1",
        "校正 2",
        "校正 3",
        "校正 4",
        "校正 5",
    ]


def test_single_cue_over_character_limit_is_split_before_completion():
    completion = CorrectionChunkEchoCompletion()
    service = AdvancedPipelineService(_profile_config(max_cues=1, max_chars=4_096), None, completion)
    source = document_from_segments([SubtitleSegment(1, 0, 10, "原文" * 3_000, "ja")])
    tracks = [
        AdvancedInputTrack(f"track-{index}", f"preset-{index}", "asr", "model", "ja", source)
        for index in range(1, 4)
    ]

    result = service.correct(tracks, language="ja", content_profile="jav")

    assert result.completion_requests > 1
    assert len(result.document["cues"]) > 1
    assert all(len(prompt) + len(options["system_prompt"]) <= 4_096 for prompt, options in completion.calls)


def test_correction_output_budget_forces_smaller_chunks():
    completion = CorrectionChunkEchoCompletion()
    service = AdvancedPipelineService(
        _profile_config(max_cues=100, max_chars=100_000, max_output_tokens=512),
        None,
        completion,
    )
    document = document_from_segments(
        [SubtitleSegment(index, index, index + 0.8, "長" * 90, "ja") for index in range(1, 13)]
    )
    tracks = [
        AdvancedInputTrack(f"track-{index}", f"preset-{index}", "asr", "model", "ja", document)
        for index in range(1, 4)
    ]

    result = service.correct(tracks, language="ja", content_profile="general")

    assert result.completion_requests > 1


def test_correction_retries_a_truncated_chunk_as_two_smaller_chunks():
    class TruncatingCompletion(CorrectionChunkEchoCompletion):
        def complete(self, prompt, **kwargs):
            payload = json.loads(prompt)
            if len(payload["output_cues"]) > 1:
                self.calls.append((prompt, kwargs))
                raise ProviderUnavailableError("provider 返回 finish_reason=length，completion 不完整")
            return super().complete(prompt, **kwargs)

    completion = TruncatingCompletion()
    service = AdvancedPipelineService(
        _profile_config(max_cues=10, max_chars=100_000, max_output_tokens=512),
        None,
        completion,
    )
    document = document_from_segments(
        [SubtitleSegment(index, index, index + 0.8, f"原文 {index}", "ja") for index in range(1, 6)]
    )
    tracks = [
        AdvancedInputTrack(f"track-{index}", f"preset-{index}", "asr", "model", "ja", document)
        for index in range(1, 4)
    ]

    result = service.correct(tracks, language="ja", content_profile="general")

    assert [cue["id"] for cue in result.document["cues"]] == [1, 2, 3, 4, 5]
    assert len(completion.calls) >= 5
    oversized_attempts = [
        len(json.loads(prompt)["output_cues"])
        for prompt, _ in completion.calls
        if len(json.loads(prompt)["output_cues"]) > 1
    ]
    assert oversized_attempts == [4, 2]


def test_correction_falls_back_to_chunking_when_whole_document_is_truncated():
    class WholeDocumentTruncation(CorrectionChunkEchoCompletion):
        def complete(self, prompt, **kwargs):
            payload = json.loads(prompt)
            if payload["task"] == "whole_film_subtitle_correction":
                self.calls.append((prompt, kwargs))
                raise ProviderUnavailableError("provider 返回 finish_reason=length，completion 不完整")
            return super().complete(prompt, **kwargs)

    completion = WholeDocumentTruncation()
    service = AdvancedPipelineService(
        _profile_config(max_cues=0, max_chars=0, max_output_tokens=0),
        None,
        completion,
    )

    result = service.correct(_tracks(), language="ja", content_profile="general")

    assert [json.loads(prompt)["task"] for prompt, _ in completion.calls] == [
        "whole_film_subtitle_correction",
        "subtitle_correction_chunk",
    ]
    assert result.document["cues"][0]["text"] == "原文 1"
