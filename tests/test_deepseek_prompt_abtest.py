from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import httpx
import pytest


SCRIPT = Path(__file__).parents[1] / "scripts" / "deepseek_prompt_abtest.py"
SPEC = importlib.util.spec_from_file_location("deepseek_prompt_abtest", SCRIPT)
assert SPEC and SPEC.loader
abtest = importlib.util.module_from_spec(SPEC)
sys.modules["deepseek_prompt_abtest"] = abtest
SPEC.loader.exec_module(abtest)


def srt_file(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "input.srt"
    path.write_text(text, encoding="utf-8")
    return path


def valid_srt() -> str:
    return (
        "1\n00:00:00,000 --> 00:00:01,000\n甲\n\n"
        "2\n00:00:02,000 --> 00:00:03,000\n乙\n\n"
        "3\n00:00:40,000 --> 00:00:41,000\n丙\n"
    )


@pytest.mark.parametrize(
    "content",
    [
        "1. one\n3. three",
        "1. one\n1. duplicate",
        "1. one\n4. four",
        "one\ntwo",
        "1. \n2. two",
        "1. one\n2. two\nextra",
        "2. two\n1. one",
    ],
)
def test_parse_numbered_is_strict(content: str) -> None:
    with pytest.raises(ValueError):
        abtest.parse_numbered(content, 2)


def test_parse_numbered_accepts_exact_sequence() -> None:
    assert abtest.parse_numbered("1. one\n2. two", 2) == ["one", "two"]


@pytest.mark.parametrize(
    "content",
    [
        "garbage",
        "1\n00:00:00,000 --> 00:00:01,000\ntext\n\nnot a block",
        "2\n00:00:00,000 --> 00:00:01,000\ntext",
        "1\n00:00:02,000 --> 00:00:01,000\ntext",
        "1\nwrong timeline\ntext",
        "1\n00:00:00,000 --> 00:00:01,000\n",
        "1\n00:00:60,000 --> 00:01:01,000\ntext",
        "1\n00:00:00,000 --> 00:00:00,000\ntext",
    ],
)
def test_parse_srt_rejects_malformed_or_unparsed_content(tmp_path: Path, content: str) -> None:
    with pytest.raises(ValueError):
        abtest.parse_srt(srt_file(tmp_path, content))


def test_parse_srt_rejects_duplicate_ids(tmp_path: Path) -> None:
    content = valid_srt().replace("3\n00:00:40", "2\n00:00:40")
    with pytest.raises(ValueError):
        abtest.parse_srt(srt_file(tmp_path, content))


def test_parse_srt_requires_strict_utf8_and_redacts_read_errors(tmp_path: Path) -> None:
    path = tmp_path / "input.srt"
    path.write_bytes(b"1\n00:00:00,000 --> 00:00:01,000\n\xff\n")
    with pytest.raises(ValueError) as exc_info:
        abtest.parse_srt(path)
    assert str(path) not in str(exc_info.value)
    assert "ff" not in str(exc_info.value)


def test_scene_batches_never_share_context() -> None:
    blocks = [
        abtest.SrtBlock(1, "00:00:00,000", "00:00:01,000", "a"),
        abtest.SrtBlock(2, "00:00:02,000", "00:00:03,000", "b"),
        abtest.SrtBlock(3, "00:01:00,000", "00:01:01,000", "c"),
    ]
    batches = abtest.iter_batches(blocks, 1, 2, 2, scene_gap_seconds=30)
    assert batches[0][1] == []
    assert batches[1][1][0].index == 1
    assert batches[2][1] == []
    assert batches[1][2] == []


def test_payload_has_disabled_thinking_and_shared_limits() -> None:
    profile = {"model": "model", "base_url": "https://example", "api_key": "secret"}
    payloads = [
        abtest.build_payload(profile, candidate, "1. x", 1, temperature=0.33, max_tokens_limit=900)
        for candidate in abtest.CANDIDATES[:2]
    ]
    assert all(item["thinking"] == {"type": "disabled"} for item in payloads)
    assert all(item["temperature"] == 0.33 for item in payloads)
    assert all(item["max_tokens"] == 512 for item in payloads)


class FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        value = self.responses.pop(0)
        if isinstance(value, BaseException):
            raise value
        return value


def response(content="1. 好", *, finish_reason="stop", status_code=200, headers=None):
    return httpx.Response(
        status_code,
        headers=headers,
        json={
            "choices": [{"message": {"content": content}, "finish_reason": finish_reason}],
            "usage": {"total_tokens": 5},
        },
        request=httpx.Request("POST", "https://example/chat/completions"),
    )


def profile():
    return {"model": "model", "base_url": "https://example", "api_key": "secret"}


def test_finish_reason_and_integrity_are_not_retried(monkeypatch) -> None:
    client = FakeClient([response(finish_reason="length")])
    monkeypatch.setattr(abtest.time, "sleep", lambda _: pytest.fail("must not retry"))
    with pytest.raises(abtest.ResponseIntegrityError):
        abtest.call_deepseek(client, profile(), abtest.CANDIDATES[0], "prompt", 1, 1, 1)
    assert len(client.calls) == 1


def test_retry_only_transient_and_honors_bounded_retry_after(monkeypatch) -> None:
    delays = []
    client = FakeClient([
        response(status_code=429, headers={"Retry-After": "999"}),
        response(status_code=500),
        response(),
    ])
    monkeypatch.setattr(abtest.time, "sleep", delays.append)
    translations, meta = abtest.call_deepseek(
        client, profile(), abtest.CANDIDATES[0], "prompt", 1, 1, 1, max_retry_wait=4
    )
    assert translations == ["好"]
    assert meta["request_count"] == 3
    assert delays == [4, 2]


def test_cache_resume_and_invalid_cache_validation(tmp_path: Path) -> None:
    cache = tmp_path / "request_cache"
    client = FakeClient([response()])
    first = abtest.call_deepseek(
        client, profile(), abtest.CANDIDATES[0], "prompt", 1, 1, 1, cache_dir=cache
    )
    assert first[1]["cache_hit"] is False
    assert len(client.calls) == 1
    client.responses = [response("1. fresh")]
    second = abtest.call_deepseek(
        client, profile(), abtest.CANDIDATES[0], "prompt", 1, 1, 1, cache_dir=cache
    )
    assert second[0] == ["好"]
    assert second[1]["cache_hit"] is True
    assert len(client.calls) == 1
    cache_file = next(cache.glob("*.json"))
    cache_file.write_text(json.dumps({"payload_sha256": "bad", "response": {}}), encoding="utf-8")
    third = abtest.call_deepseek(
        client, profile(), abtest.CANDIDATES[0], "prompt", 1, 1, 1, cache_dir=cache
    )
    assert third[0] == ["fresh"]
    assert len(client.calls) == 2


def test_budget_stops_before_network() -> None:
    client = FakeClient([response()])
    budget = abtest.RequestBudget(max_requests=0)
    with pytest.raises(abtest.BudgetExceeded):
        abtest.call_deepseek(client, profile(), abtest.CANDIDATES[0], "prompt", 1, 1, 1, budget=budget)
    assert client.calls == []


def test_budget_reserves_input_and_output_before_post() -> None:
    payload = abtest.build_payload(profile(), abtest.CANDIDATES[0], "prompt", 1)
    input_tokens = abtest.estimate_input_tokens(payload)
    output_tokens = payload["max_tokens"]
    budget = abtest.RequestBudget(max_total_tokens=input_tokens + output_tokens - 1)
    client = FakeClient([response()])
    with pytest.raises(abtest.BudgetExceeded):
        abtest.call_deepseek(
            client,
            profile(),
            abtest.CANDIDATES[0],
            "prompt",
            1,
            1,
            1,
            budget=budget,
        )
    assert client.calls == []


def test_atomic_helpers_leave_only_final_files(tmp_path: Path) -> None:
    text_target = tmp_path / "nested" / "output.srt"
    json_target = tmp_path / "nested" / "report.json"
    abtest._atomic_text_write(text_target, "1\ntranslated\n")
    abtest._atomic_json_write(json_target, {"request_count": 1})
    assert text_target.read_text(encoding="utf-8") == "1\ntranslated\n"
    assert json.loads(json_target.read_text(encoding="utf-8")) == {"request_count": 1}
    assert list(text_target.parent.glob("*.tmp")) == []


def test_output_containment(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(abtest, "ROOT", tmp_path)
    (tmp_path / "cache").mkdir()
    assert abtest.ensure_output_dir(tmp_path / "cache" / "run").is_relative_to(tmp_path / "cache")
    with pytest.raises(ValueError):
        abtest.ensure_output_dir(tmp_path / "outside")


def test_input_containment(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(abtest, "ROOT", tmp_path)
    cache = tmp_path / "cache"
    cache.mkdir()
    inside = srt_file(cache, valid_srt())
    assert abtest.ensure_input_path(inside) == inside.resolve()
    with pytest.raises(ValueError):
        abtest.ensure_input_path(srt_file(tmp_path, valid_srt()))


def test_dry_run_report_contains_no_source_text_or_path(tmp_path: Path) -> None:
    source = srt_file(tmp_path, valid_srt())
    blocks = abtest.parse_srt(source)
    report = abtest.build_dry_run_report(
        blocks,
        [abtest.CANDIDATES[0]],
        batch_size=2,
        context_before=1,
        context_after=1,
        scene_gap_seconds=30,
        temperature=0.2,
        max_tokens_limit=900,
        max_requests=1,
        max_total_tokens=1000,
    )
    serialized = json.dumps(report, ensure_ascii=False)
    assert str(source) not in serialized
    assert "甲" not in serialized and "乙" not in serialized and "丙" not in serialized
    assert abtest.SUBTITLE_SYSTEM_PROMPT[:40] not in serialized
    assert report["logical_requests"] == report["request_count"] == 2
    assert report["worst_case_network_attempts"] == 6
    assert report["aggregate_reserved_upper_bound"] == (
        report["aggregate_estimated_input_tokens"] + report["aggregate_max_output_tokens"]
    ) * 3


def test_candidates_are_cumulative_ablation() -> None:
    raw, subtitle, context, faithful_natural = abtest.CANDIDATES
    assert [candidate.key for candidate in abtest.CANDIDATES] == [
        "raw",
        "subtitle",
        "context",
        "faithful-natural",
    ]
    assert raw.system_prompt == subtitle.system_prompt == context.system_prompt
    assert faithful_natural.system_prompt == raw.system_prompt
    assert raw.use_context is False and subtitle.use_context is False and context.use_context is True
    assert faithful_natural.use_context is False
    assert subtitle.user_instructions[: len(raw.user_instructions)] == raw.user_instructions
    assert subtitle.user_instructions[len(raw.user_instructions) :] == abtest.STYLE_INSTRUCTIONS
    assert context.user_instructions == subtitle.user_instructions
    assert faithful_natural.user_instructions[: len(raw.user_instructions)] == raw.user_instructions
    assert faithful_natural.user_instructions[len(raw.user_instructions) :] == abtest.FAITHFUL_NATURAL_INSTRUCTIONS
    assert len({abtest.candidate_hash(candidate) for candidate in abtest.CANDIDATES}) == 4


def test_only_scene_context_candidate_receives_context() -> None:
    batch = [abtest.SrtBlock(2, "00:00:02,000", "00:00:03,000", "current")]
    before = [abtest.SrtBlock(1, "00:00:00,000", "00:00:01,000", "before")]
    after = [abtest.SrtBlock(3, "00:00:04,000", "00:00:05,000", "after")]
    raw, subtitle, context, faithful_natural = abtest.CANDIDATES
    raw_prompt = abtest.build_user_prompt(batch, raw, before, after)
    subtitle_prompt = abtest.build_user_prompt(batch, subtitle, before, after)
    context_prompt = abtest.build_user_prompt(batch, context, before, after)
    faithful_prompt = abtest.build_user_prompt(batch, faithful_natural, before, after)
    assert "前文" not in raw_prompt and "后文" not in raw_prompt
    assert "前文" not in subtitle_prompt and "后文" not in subtitle_prompt
    assert "前文" not in faithful_prompt and "后文" not in faithful_prompt
    assert "前文 1. before" in context_prompt and "后文 3. after" in context_prompt
    assert "current" in raw_prompt and "current" in subtitle_prompt and "current" in context_prompt


def test_dry_run_hashes_and_budget_numbers_cover_all_candidates(tmp_path: Path) -> None:
    blocks = abtest.parse_srt(srt_file(tmp_path, valid_srt()))
    report = abtest.build_dry_run_report(
        blocks,
        abtest.CANDIDATES,
        batch_size=2,
        context_before=1,
        context_after=1,
        scene_gap_seconds=30,
        temperature=0.2,
        max_tokens_limit=900,
        max_requests=10,
        max_total_tokens=9999,
        max_attempts=2,
    )
    assert len({item["hash"] for item in report["candidates"]}) == 4
    assert report["logical_requests"] == 8
    assert report["worst_case_network_attempts"] == 16
    assert report["aggregate_reserved_upper_bound"] == (
        report["aggregate_estimated_input_tokens"] + report["aggregate_max_output_tokens"]
    ) * 2
