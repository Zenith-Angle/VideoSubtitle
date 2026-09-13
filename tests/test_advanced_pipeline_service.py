from __future__ import annotations

import json

import pytest

from video_subtitle.domain.models import SubtitleSegment
from video_subtitle.infra.completion_clients import CompletionResponse
from video_subtitle.infra.completion_clients import CompletionValidationError
from video_subtitle.infra.errors import TranslationInterrupted
from video_subtitle.infra.errors import ProviderUnavailableError
from video_subtitle.infra.errors import AgentNeedsAttention
from video_subtitle.services.advanced_pipeline_service import (
    AdvancedPipelineConfig,
    AdvancedPipelineService as CurrentPipeline,
    document_from_segments,
    parse_document_text,
)




class LegacyPipeline(CurrentPipeline):
    """Explicit compatibility coverage for the retired per-cue protocol."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.semantic_units = False

AdvancedPipelineService = LegacyPipeline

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


def _source():
    return document_from_segments([SubtitleSegment(1, 0, 1, "原文", "ja")])


def test_two_stages_preserve_manifest_and_pass_custom_prompts():
    completion = CompletionSequence([
        {"cues": [{"id": 1, "start_ms": 0, "end_ms": 1000, "text": text}]}
        for text in ("校正原文", "完整译文")
    ])
    service = AdvancedPipelineService(
        {}, AdvancedPipelineConfig(correction_prompt="用户校正提示", translation_prompt="用户翻译提示"), completion,
    )
    corrected = service.correct(_source(), language="ja", content_profile="jav", glossary={"术语": "译法"})
    translated = service.translate(corrected.document, content_profile="jav")
    first = json.loads(completion.calls[0][0])
    second = json.loads(completion.calls[1][0])
    assert first["core_document"] == _source()
    assert "tracks" not in first
    assert second["core_document"] == corrected.document
    assert "用户校正提示" in completion.calls[0][1]["system_prompt"]
    assert "adult-video dialogue" in completion.calls[0][1]["system_prompt"]
    assert "用户翻译提示" in completion.calls[1][1]["system_prompt"]
    assert "JAV 成人内容翻译规则" in completion.calls[1][1]["system_prompt"]
    assert translated.segments[0].text == "完整译文"
    assert translated.segments[0].end == 1
    for _, options in completion.calls:
        assert options["response_format"] == {"type": "json_object"}
        assert options["max_tokens"] is None
        assert options["thinking"] is None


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
                "cues": [{"id": 1, "start_ms": 0, "end_ms": 1000, "text": "校正"}],
            }
        ]
    )
    service = AdvancedPipelineService({}, None, completion)
    corrected = service.correct(_source(), language="ja", content_profile="jav")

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
                "cues": [{"id": 1, "start_ms": 0, "end_ms": 1000, "text": "译文"}],
            }
        ]
    )
    service = AdvancedPipelineService({}, None, completion)
    source = document_from_segments([SubtitleSegment(1, 0, 1, "hello", "en")])

    service.translate(source, content_profile="general", source_stage="basic")

    payload = json.loads(completion.calls[0][0])
    assert payload["source_stage"] == "basic"
    assert payload["core_document"] == source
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
        cues = [dict(cue, text=f"译文 {cue['id']}") for cue in payload["core_document"]["cues"]]
        if self.mutate:
            cues = self.mutate(cues)
        # Real OpenAI-compatible providers may omit the redundant schema field.
        output = cues if self.list_root else {"cues": cues}
        return CompletionResponse(json.dumps(output, ensure_ascii=False), "remote", "model", {}, "stop")


def _profile_config(*, max_cues=2, max_chars=100_000):
    return {
        "llm": {
            "fallback_chain": ["remote"],
            "profiles": {
                "remote": {
                    "provider": "openai-completions",
                    "max_cues_per_request": max_cues,
                    "max_request_chars": max_chars,
                    "max_output_tokens": 1024,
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
        assert len(payload["core_document"]["cues"]) <= 2
        assert len(payload["context_before"]) <= 4
        assert len(payload["context_after"]) <= 4
        assert "only id and text" in options["system_prompt"]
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


@pytest.mark.parametrize(
    "mutate",
    [
        lambda cues: [dict(cue, id=0) for cue in cues],
        lambda cues: [dict(cue, id=cue["id"] + 1) for cue in reversed(cues)],
        lambda cues: [dict(cue, start_ms=cue["start_ms"] + 1) for cue in cues],
        lambda cues: cues[:-1],
    ],
)
def test_chunked_translation_rejects_manifest_changes_before_local_renumbering(mutate):
    service = AdvancedPipelineService(_profile_config(), None, ChunkEchoCompletion(mutate))
    source = document_from_segments(
        [SubtitleSegment(index, index, index + 0.8, f"原文 {index}", "ja") for index in range(1, 3)]
    )

    with pytest.raises(AgentNeedsAttention):
        service.translate(source, content_profile="jav", source_stage="basic")


def test_translation_character_budget_counts_system_prompt_and_glossary():
    completion = ChunkEchoCompletion()
    service = AdvancedPipelineService(_profile_config(max_cues=5, max_chars=4_096), None, completion)
    service.max_request_chars = len(service._chunk_system_prompt("jav")) + 1400
    source = document_from_segments(
        [SubtitleSegment(index, index, index + 0.8, f"原文 {index}" * 30, "ja") for index in range(1, 6)]
    )

    result = service.translate(
        source,
        content_profile="jav",
        source_stage="basic",
        glossary={"术语": "译法" * 200},
    )

    assert result.completion_requests > 1
    assert all(len(prompt) + len(options["system_prompt"]) <= service.max_request_chars for prompt, options in completion.calls)


def test_advanced_correction_rejects_oversized_whole_document_before_completion():
    completion = ChunkEchoCompletion()
    service = AdvancedPipelineService(_profile_config(max_cues=50, max_chars=4_096), None, completion)
    oversized = document_from_segments([SubtitleSegment(1, 0, 1, "原文" * 3_000, "ja")])
    with pytest.raises(ProviderUnavailableError, match="第 1 条字幕"):
        service.correct(oversized, language="ja", content_profile="jav")

    assert completion.calls == []


def test_single_cue_over_character_limit_fails_before_completion_after_context_is_removed():
    completion = ChunkEchoCompletion()
    service = AdvancedPipelineService(_profile_config(max_cues=1, max_chars=4_096), None, completion)
    source = document_from_segments([SubtitleSegment(1, 0, 1, "原文" * 3_000, "ja")])

    with pytest.raises(AgentNeedsAttention, match="等待继续"):
        service.translate(source, content_profile="jav", source_stage="basic")

    assert completion.calls == []


def test_compact_translation_retains_timestamps_and_reuses_verified_chunks(tmp_path):
    class Compact:
        name = "compact"
        def __init__(self): self.calls = []
        def complete(self, prompt, **kwargs):
            payload = json.loads(prompt)
            self.calls.append(payload)
            return CompletionResponse(json.dumps({"cues": [{"id": c["id"], "text": "译文"}
                for c in payload["core_document"]["cues"]]}), self.name, "m", finish_reason="stop")
    source = document_from_segments([SubtitleSegment(i, i, i + .8, "hello", "en") for i in range(1, 6)])
    client = Compact()
    service = AdvancedPipelineService(_profile_config(), None, client)
    first = service.translate(source, content_profile="general", checkpoint_dir=tmp_path)
    assert len(client.calls) == 3
    assert [c["id"] for c in client.calls[1]["previous_translations"]] == [1, 2]
    second = service.translate(source, content_profile="general", checkpoint_dir=tmp_path)
    assert len(client.calls) == 3
    assert first.document == second.document
    assert second.completion_requests == second.provider_attempts == 0
    assert [(c["start_ms"], c["end_ms"]) for c in second.document["cues"]] == [(c["start_ms"], c["end_ms"]) for c in source["cues"]]
    service.translation_instructions = "new instructions"
    service.translate(source, content_profile="general", checkpoint_dir=tmp_path)
    assert len(client.calls) == 6


def test_failed_later_chunk_does_not_discard_saved_translation(tmp_path):
    class Recover(ChunkEchoCompletion):
        fail = True
        def complete(self, prompt, **kwargs):
            if self.fail and json.loads(prompt)["core_document"]["cues"][0]["id"] == 3:
                raise ProviderUnavailableError("HTTP 503")
            return super().complete(prompt, **kwargs)
    source = document_from_segments([SubtitleSegment(i, i, i + .8, "hello", "en") for i in range(1, 5)])
    client = Recover()
    service = AdvancedPipelineService(_profile_config(), None, client)
    with pytest.raises(AgentNeedsAttention, match="进度已保存"):
        service.translate(source, content_profile="general", checkpoint_dir=tmp_path)
    assert len(client.calls) == 1
    client.fail = False
    result = service.translate(source, content_profile="general", checkpoint_dir=tmp_path)
    assert len(client.calls) == 2
    assert len(result.segments) == 4
    assert result.completion_requests == 1


def test_bad_large_group_is_split_and_all_cues_are_revalidated():
    client = ChunkEchoCompletion(lambda cues: cues[:-1] if len(cues) > 1 else cues)
    service = AdvancedPipelineService(_profile_config(), None, client)
    source = document_from_segments([SubtitleSegment(i, i, i + .8, "hello", "en") for i in range(1, 3)])
    result = service.translate(source, content_profile="general")
    assert [c["id"] for c in result.document["cues"]] == [1, 2]
    assert result.completion_requests == result.provider_attempts == 3
    assert service.warnings


def test_chinese_translation_rejects_leftover_kana_but_honors_glossary():
    service = AdvancedPipelineService({}, None, CompletionSequence([]))
    source = _source()["cues"]
    response = CompletionResponse(json.dumps({"cues": [{"id": 1, "text": "你好。うん"}]}), "test")
    with pytest.raises(CompletionValidationError, match="假名"):
        service._validate_chunk_response(response, source, language="zh")
    document, _ = service._validate_chunk_response(response, source, language="zh", allowed_terms=("うん",))
    assert document["cues"][0]["text"] == "你好。うん"
