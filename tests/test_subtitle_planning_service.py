from __future__ import annotations

from dataclasses import dataclass
import json
from types import SimpleNamespace

import pytest

from video_subtitle.infra.completion_clients import CompletionResponse
from video_subtitle.infra.errors import TranslationInterrupted
from video_subtitle.services.subtitle_planning_service import PlanningConfig, SubtitlePlanningService


@dataclass
class Segment:
    index: int
    start: int
    end: int
    text: str
    language: str = "auto"
    translation: str = ""
    source_ids: tuple[int, ...] = ()

    def __post_init__(self):
        if not self.source_ids:
            self.source_ids = (self.index,)


class FakeClient:
    name = "fake"

    def __init__(self, payload: dict):
        self.payload = payload
        self.prompts: list[str] = []

    def complete(self, prompt, **kwargs):
        self.prompts.append(prompt)
        return CompletionResponse(json.dumps(self.payload, ensure_ascii=False), "fake", "test-model")


class SequenceFakeClient:
    name = "fake-sequence"

    def __init__(self, payloads: list[dict]):
        self.payloads = iter(payloads)

    def complete(self, prompt, **kwargs):
        return CompletionResponse(json.dumps(next(self.payloads), ensure_ascii=False), "fake", "test-model")


def test_long_ah_is_capped_before_next_caption() -> None:
    client = FakeClient({"source_ids": [1], "layout_op": "keep", "original_text": "啊", "edits": [], "output_parts": ["啊"]})
    service = SubtitlePlanningService(client)
    result = service.plan("pre", [Segment(1, 0, 20_000, "啊"), Segment(2, 20_000, 21_000, "好")])
    assert result.segments[0].end <= 1_800
    assert result.segments[1].start == 20_000


def test_three_short_adjacent_segments_are_candidate_but_normal_short_dialogue_is_not() -> None:
    fake = FakeClient({"source_ids": [1, 2, 3], "layout_op": "keep", "original_text": "啊\n嗯\n哦", "edits": [], "output_parts": ["啊", "嗯", "哦"]})
    service = SubtitlePlanningService(fake)
    candidate = service.plan("pre", [Segment(1, 0, 5_000, "啊"), Segment(2, 5_020, 10_000, "嗯"), Segment(3, 10_020, 15_000, "哦")])
    assert candidate.summary["candidate_windows"] == 1
    normal = service.plan("pre", [Segment(1, 0, 1_000, "啊"), Segment(2, 1_020, 2_020, "嗯"), Segment(3, 2_040, 3_040, "哦")])
    assert normal.summary["candidate_windows"] == 0


def test_single_long_dialogue_can_split_into_multiple_natural_cues() -> None:
    original = "第一句很长。第二句也很长。"
    client = FakeClient({
        "source_ids": [1],
        "layout_op": "split",
        "original_text": original,
        "edits": [],
        "output_parts": ["第一句很长。", "第二句也很长。"],
    })
    result = SubtitlePlanningService(client).plan("pre", [Segment(1, 0, 8_000, original)])

    assert [item.text for item in result.segments] == ["第一句很长。", "第二句也很长。"]
    assert result.segments[0].end < result.segments[1].start
    assert result.segments[-1].end <= 8_000


def test_low_confidence_edit_is_skipped_and_post_does_not_mutate_input() -> None:
    original = Segment(1, 0, 8_000, "hello", translation="你好")
    client = FakeClient({"source_ids": [1], "layout_op": "keep", "original_text": "你好", "edits": [{"kind": "repair", "start": 1, "end": 2, "replacement": "您", "confidence": 0.5}], "output_parts": ["你好"]})
    result = SubtitlePlanningService(client).plan("post", [original])
    assert original.translation == "你好"
    assert result.segments[0].translation == "你好"
    assert any("低置信" in warning for warning in result.warnings)


def test_reindexing_does_not_mutate_untouched_input_segments() -> None:
    source = [Segment(10, 0, 1_000, "正常字幕"), Segment(20, 1_020, 2_020, "另一句正常字幕")]

    result = SubtitlePlanningService(None).plan("pre", source)

    assert [item.index for item in result.segments] == [1, 2]
    assert [item.index for item in source] == [10, 20]


def test_separate_windows_are_applied_from_end_without_index_shift() -> None:
    source = [
        Segment(1, 0, 4_000, "啊呀"),
        Segment(2, 4_020, 5_020, "中间一句完整字幕"),
        Segment(3, 5_040, 9_040, "嗯好"),
    ]
    client = SequenceFakeClient([
        {"source_ids": [3], "layout_op": "split", "original_text": "嗯好", "edits": [], "output_parts": ["嗯", "好"]},
        {"source_ids": [1], "layout_op": "split", "original_text": "啊呀", "edits": [], "output_parts": ["啊", "呀"]},
    ])
    config = PlanningConfig(merge_candidate_gap_cues=0, min_duration_ms=500)

    result = SubtitlePlanningService(client, config).plan("pre", source)

    assert [item.text for item in result.segments] == ["啊", "呀", "中间一句完整字幕", "嗯", "好"]
    assert result.summary["accepted"] == 2
    assert result.summary["fallback_windows"] == 0


def test_candidate_window_never_exceeds_configured_cue_cap() -> None:
    source = [Segment(index, index * 4_020, index * 4_020 + 4_000, "啊") for index in range(1, 9)]
    config = PlanningConfig(max_window_cues=3, merge_candidate_gap_cues=6)

    result = SubtitlePlanningService(None, config).plan("pre", source)

    assert result.summary["candidate_windows"] >= 3
    assert all("窗口" in warning for warning in result.warnings)


def test_invalid_ids_fall_back_without_stopping() -> None:
    client = FakeClient({"source_ids": [2, 1], "layout_op": "keep", "original_text": "啊\n嗯\n哦", "edits": [], "output_parts": ["啊", "嗯", "哦"]})
    source = [Segment(1, 0, 5_000, "啊"), Segment(2, 5_020, 10_000, "嗯"), Segment(3, 10_020, 15_000, "哦")]
    result = SubtitlePlanningService(client).plan("pre", source)
    assert result.segments[0].text == "啊"
    assert result.summary["fallback_windows"] == 1


def test_merge_can_remove_only_source_cue_boundaries_without_edit() -> None:
    client = FakeClient({
        "source_ids": [1, 2, 3],
        "layout_op": "merge",
        "original_text": "你\n好\n啊",
        "edits": [],
        "output_parts": ["你好啊"],
    })
    source = [Segment(1, 0, 4_000, "你"), Segment(2, 4_020, 8_020, "好"), Segment(3, 8_040, 12_040, "啊")]

    result = SubtitlePlanningService(client).plan("pre", source)

    assert [item.text for item in result.segments] == ["你好啊"]
    assert result.summary["accepted"] == 1


def test_output_parts_object_shape_from_live_provider_is_safely_normalized() -> None:
    client = FakeClient({
        "source_ids": [1, 2, 3],
        "layout_op": "merge",
        "original_text": "你\n好\n啊",
        "edits": [],
        "output_parts": [{"source_ids": [1, 2, 3], "text": "你好啊"}],
    })
    source = [Segment(1, 0, 4_000, "你"), Segment(2, 4_020, 8_020, "好"), Segment(3, 8_040, 12_040, "啊")]

    result = SubtitlePlanningService(client).plan("pre", source)

    assert [item.text for item in result.segments] == ["你好啊"]
    assert any("output_parts 对象格式" in warning for warning in result.warnings)


def test_output_parts_object_cannot_reference_source_outside_window() -> None:
    client = FakeClient({
        "source_ids": [1],
        "layout_op": "keep",
        "original_text": "啊",
        "edits": [],
        "output_parts": [{"source_ids": [99], "text": "啊"}],
    })

    result = SubtitlePlanningService(client).plan("pre", [Segment(1, 0, 4_000, "啊")])

    assert result.summary["fallback_windows"] == 1
    assert any("窗口外 source_ids" in warning for warning in result.warnings)


def test_repair_cannot_bypass_predictive_completion_gate() -> None:
    client = FakeClient({
        "source_ids": [1],
        "layout_op": "keep",
        "original_text": "残句",
        "edits": [{"kind": "repair", "start": 2, "end": 2, "replacement": "补全", "confidence": 1.0}],
        "output_parts": ["残句补全"],
    })

    result = SubtitlePlanningService(client, PlanningConfig(predictive_completion=False)).plan("pre", [Segment(1, 0, 4_000, "残句")])

    assert result.segments[0].text == "残句"
    assert result.summary["fallback_windows"] == 1
    assert any("repair edit 不得用于插入" in warning for warning in result.warnings)


def test_high_confidence_predictive_completion_is_applied_when_enabled() -> None:
    client = FakeClient({
        "source_ids": [1],
        "layout_op": "keep",
        "original_text": "残句",
        "edits": [{"kind": "completion", "start": 2, "end": 2, "replacement": "补全", "confidence": 0.98, "evidence_scope": "predictive"}],
        "output_parts": ["残句补全"],
    })

    result = SubtitlePlanningService(client, PlanningConfig(predictive_completion=True)).plan("pre", [Segment(1, 0, 4_000, "残句")])

    assert result.segments[0].text == "残句补全"
    assert result.summary["accepted"] == 1


def test_adjacent_completion_requires_real_adjacent_source_ids() -> None:
    client = FakeClient({
        "source_ids": [1],
        "layout_op": "keep",
        "original_text": "如果你",
        "edits": [{"kind": "completion", "start": 3, "end": 3, "replacement": "愿意", "confidence": 0.93, "evidence_scope": "adjacent", "evidence_source_ids": [99]}],
        "output_parts": ["如果你愿意"],
    })

    result = SubtitlePlanningService(client, PlanningConfig(predictive_completion=True)).plan("pre", [Segment(1, 0, 1_000, "如果你")])

    assert result.segments[0].text == "如果你"
    assert any("邻接证据 ID 无效" in warning for warning in result.warnings)


def test_verified_adjacent_completion_uses_adjacent_threshold() -> None:
    client = FakeClient({
        "source_ids": [1],
        "layout_op": "keep",
        "original_text": "如果你",
        "edits": [{"kind": "completion", "start": 3, "end": 3, "replacement": "愿意", "confidence": 0.93, "evidence_scope": "adjacent", "evidence_source_ids": [2]}],
        "output_parts": ["如果你愿意"],
    })
    source = [Segment(1, 0, 1_000, "如果你"), Segment(2, 1_020, 2_020, "我们就继续")]

    result = SubtitlePlanningService(client, PlanningConfig(predictive_completion=False)).plan("pre", source)

    assert result.segments[0].text == "如果你愿意"
    assert result.summary["accepted"] == 1


def test_non_finite_confidence_is_rejected() -> None:
    client = FakeClient({
        "source_ids": [1],
        "layout_op": "keep",
        "original_text": "错句",
        "edits": [{"kind": "repair", "start": 0, "end": 1, "replacement": "正", "confidence": "NaN"}],
        "output_parts": ["正句"],
    })

    result = SubtitlePlanningService(client).plan("pre", [Segment(1, 0, 4_000, "错句")])

    assert result.segments[0].text == "错句"
    assert any("有限数值" in warning for warning in result.warnings)


def test_post_prompt_contains_source_text_and_canonical_edit_basis() -> None:
    client = FakeClient({"source_ids": [1], "layout_op": "keep", "original_text": "残句", "edits": [], "output_parts": ["残句"]})

    SubtitlePlanningService(client).plan("post", [Segment(1, 0, 4_000, "途切れ", translation="残句")])

    payload = json.loads(client.prompts[0])
    assert payload["canonical_original_text"] == "残句"
    assert payload["window"][0]["source_text"] == "途切れ"


def test_candidate_windows_do_not_cross_normal_dialogue() -> None:
    source = [
        Segment(1, 0, 4_000, "啊"),
        Segment(2, 10_000, 11_000, "这是中间的完整对白"),
        Segment(3, 20_000, 21_000, "这里也是正常对白"),
        Segment(4, 40_000, 44_000, "嗯"),
    ]

    result = SubtitlePlanningService(None, PlanningConfig(merge_candidate_gap_cues=6)).plan("pre", source)

    assert result.summary["candidate_windows"] == 2


def test_completion_interruption_is_never_downgraded_to_warning() -> None:
    class InterruptedClient:
        name = "interrupted"

        def complete(self, prompt, **kwargs):
            raise TranslationInterrupted("任务已取消")

    with pytest.raises(TranslationInterrupted):
        SubtitlePlanningService(InterruptedClient()).plan("pre", [Segment(1, 0, 4_000, "啊")])


def test_invalid_cached_plan_is_deleted_and_retried(tmp_path) -> None:
    original_payload = {"source_ids": [1], "layout_op": "keep", "original_text": "啊", "edits": [], "output_parts": ["啊"]}
    service = SubtitlePlanningService(FakeClient(original_payload), PlanningConfig(cache_dir=tmp_path, predictive_completion=True))
    source = [Segment(1, 0, 4_000, "啊")]
    service.plan("pre", source)
    cache_file = next((tmp_path / "planning").glob("*.json"))
    cache_file.write_text(json.dumps({"source_ids": [999]}), encoding="utf-8")
    service.completion_client = FakeClient({
        "source_ids": [1],
        "layout_op": "keep",
        "original_text": "啊",
        "edits": [{"kind": "completion", "start": 1, "end": 1, "replacement": "呀", "confidence": 0.98, "evidence_scope": "predictive", "evidence_source_ids": []}],
        "output_parts": ["啊呀"],
    })

    result = service.plan("pre", source)

    assert result.segments[0].text == "啊呀"
    assert any("规划缓存未通过校验" in warning for warning in result.warnings)


def test_cache_identity_includes_provider_reasoning_options() -> None:
    client = FakeClient({})
    client.config = SimpleNamespace(model="m", base_url="https://example.invalid", thinking="enabled", reasoning_effort="high")

    identity = SubtitlePlanningService(client).cache_identity("pre", [Segment(1, 0, 1_000, "正常字幕")])

    assert identity["provider_options"] == [{"thinking": "enabled", "reasoning_effort": "high"}]
    assert identity["system_prompt_hash"]


def test_cache_identity_changes_with_stage_and_translation() -> None:
    service = SubtitlePlanningService(None, PlanningConfig())
    source = [Segment(1, 0, 200, "啊")]
    pre = service.cache_identity("pre", source)
    post = service.cache_identity("post", [Segment(1, 0, 200, "啊", translation="ah")])
    assert pre["stage"] != post["stage"]
    assert pre["translation"] != post["translation"]
    assert "api_key" not in json.dumps(pre)
