from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from video_subtitle.services.asr_consensus_service import (
    ASRConsensusService,
    ASRTrack,
    ConsensusConfig,
)


def track(name: str, cues, *, error=None) -> ASRTrack:
    return ASRTrack(name, "fake", name, cues, {"beam": 5}, "ja", error, name)


class FakeCompletion:
    name = "fake-completion"
    model = "fake-model"

    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def complete(self, prompt, *, system_prompt="", check_interrupt=None, timeout=None, **kwargs):
        if check_interrupt:
            check_interrupt()
        self.calls.append((prompt, system_prompt))
        self.last_options = {"timeout": timeout, **kwargs}
        return type("Response", (), {"text": self.payload, "provider": "fake", "model": "fake-model"})()


def base_tracks():
    anchor = [(0, 1, "hello"), (1.2, 2.2, "world")]
    aux = [(0, 1, "hello"), (1.2, 2.2, "world")]
    return track("anchor", anchor), track("aux", aux)


def test_anchor_switch_and_all_bad_failure():
    anchor, aux = base_tracks()
    bad = track("bad", [(0, 1, "x" * 20)] * 8)
    service = ASRConsensusService(config=ConsensusConfig(max_identical_run=8))
    result = service.consensus([bad, aux], anchor_id="bad")
    assert result.summary["anchor_track_id"] == "aux"
    assert any("anchor" in warning for warning in result.warnings)
    with pytest.raises(ValueError, match="没有健康"):
        service.consensus([track("empty", [])])


def test_window_prompt_has_each_track_once_and_monotonic_ids():
    anchor = track("a", [(0, 1, "one"), (10, 11, "two"), (20, 21, "three")])
    aux = track("b", [(0, 21, "one two three")])
    client = FakeCompletion('{"items":[{"id":"1","text":"one","evidence_track_ids":[]},{"id":"2","text":"two","evidence_track_ids":[]},{"id":"3","text":"three","evidence_track_ids":[]}]}')
    result = ASRConsensusService(client, ConsensusConfig(scene_gap_seconds=30, max_window_cues=2, long_cue_seconds=30)).consensus([anchor, aux])
    assert [item.id for item in result.segments] == ["1", "2", "3"]
    assert len(client.calls) == 2
    for prompt, _ in client.calls:
        payload = json.loads(prompt)
        assert [item["track_id"] for item in payload["tracks"]].count("b") == 1
    assert all("anchor supplies only the immutable cue IDs and timestamps" in call[1] for call in client.calls)
    assert all("timestamp boundaries can drift by about two seconds" in call[1] for call in client.calls)
    assert all("not an independent majority" in call[1] for call in client.calls)
    assert all("anchor_evidence table" in call[1] for call in client.calls)


def test_strict_json_and_per_cue_evidence_fallback():
    anchor = track("a", [(0, 1, "hello"), (1.1, 2.1, "world")])
    aux = track("b", [(0, 1, "hello"), (1.1, 2.1, "world")])
    payload = '{"items":[{"id":"1","text":"HELLO!","evidence_track_ids":["a","b"]},{"id":"2","text":"WRONG UNRELATED","evidence_track_ids":["a"]}]}'
    result = ASRConsensusService(FakeCompletion(payload)).consensus([anchor, aux])
    assert result.segments[0].text == "HELLO!"
    assert result.segments[1].text == "world"
    bad = ASRConsensusService(FakeCompletion("prefix {\"items\": []}" )).consensus([anchor, aux])
    assert [item.text for item in bad.segments] == ["hello", "world"]


def test_few_tracks_does_not_request_and_cache_provenance_and_corruption(tmp_path: Path):
    anchor, _ = base_tracks()
    client = FakeCompletion('{"items":[]}')
    service = ASRConsensusService(client, ConsensusConfig(cache_dir=tmp_path, min_usable_tracks=2))
    result = service.consensus([anchor], media_fingerprint="media-1", language="ja")
    assert not client.calls
    cache = next(tmp_path.glob("*.json"))
    payload = json.loads(cache.read_text(encoding="utf-8"))
    assert payload["provenance"]["media_fingerprint"] == "media-1"
    cache.write_text("not-json", encoding="utf-8")
    service.consensus([anchor], media_fingerprint="media-1", language="ja")
    assert not client.calls


def test_cache_identity_binds_sanitized_completion_chain(tmp_path: Path):
    anchor, aux = base_tracks()
    payload = '{"items":[{"id":"1","text":"hello","evidence_track_ids":[]},{"id":"2","text":"world","evidence_track_ids":[]}]}'
    first = FakeCompletion(payload)
    first.model = "model-a"
    first.config = SimpleNamespace(
        model="model-a",
        base_url="https://user:password@example.invalid/v1?api_key=TOPSECRET",
        api_key="secret-must-not-be-cached",
    )
    ASRConsensusService(first, ConsensusConfig(cache_dir=tmp_path)).consensus(
        [anchor, aux], media_fingerprint="media"
    )

    second = FakeCompletion(payload)
    second.model = "model-b"
    second.config = SimpleNamespace(
        model="model-b",
        base_url="https://example.invalid/v1",
        api_key="another-secret",
    )
    ASRConsensusService(second, ConsensusConfig(cache_dir=tmp_path)).consensus(
        [anchor, aux], media_fingerprint="media"
    )

    cache_files = list(tmp_path.glob("*.json"))
    assert len(cache_files) == 2
    serialized = "\n".join(path.read_text(encoding="utf-8") for path in cache_files)
    assert "model-a" in serialized and "model-b" in serialized
    assert "secret-must-not-be-cached" not in serialized
    assert "another-secret" not in serialized
    assert "TOPSECRET" not in serialized
    assert "password" not in serialized
    assert "example.invalid" not in serialized


def test_cancel_does_not_write_cache(tmp_path: Path):
    anchor, aux = base_tracks()
    client = FakeCompletion('{"items":[{"id":"1","text":"hello","evidence_track_ids":[]},{"id":"2","text":"world","evidence_track_ids":[]}]}' )
    count = 0

    def interrupt():
        nonlocal count
        count += 1
        if count > 2:
            raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        ASRConsensusService(client, ConsensusConfig(cache_dir=tmp_path)).consensus([anchor, aux], check_interrupt=interrupt)
    assert not list(tmp_path.glob("*.json"))


def test_failed_window_is_not_cached_and_retries(tmp_path: Path):
    anchor, aux = base_tracks()

    class SequenceCompletion(FakeCompletion):
        def __init__(self):
            super().__init__("not-json")
            self.responses = [
                "not-json",
                '{"items":[{"id":"1","text":"hello","evidence_track_ids":[]},{"id":"2","text":"world","evidence_track_ids":[]}]}',
            ]

        def complete(self, prompt, *, system_prompt="", check_interrupt=None, timeout=None):
            self.calls.append((prompt, system_prompt))
            return self.responses.pop(0)

    client = SequenceCompletion()
    service = ASRConsensusService(client, ConsensusConfig(cache_dir=tmp_path))
    first = service.consensus([anchor, aux])
    assert first.segments[0].text == "hello"
    assert not list(tmp_path.glob("*.json"))
    second = service.consensus([anchor, aux])
    assert second.summary["llm_windows"] == 1
    assert len(list(tmp_path.glob("*.json"))) == 1


def test_degraded_auxiliary_duplicate_elsewhere_can_support_local_rewrite():
    anchor = track("anchor", [(0, 1, "one"), (2, 3, "two"), (4, 5, "better")])
    # The first two auxiliary cues are a repeated run. The third cue is locally
    # healthy and must remain usable despite the auxiliary track being degraded.
    aux = track("large-v3-turbo", [(0, 1, "LOOP"), (1.1, 2.1, "LOOP"), (4, 5, "better")])
    client = FakeCompletion(
        '{"items":['
        '{"id":"1","text":"one","evidence_track_ids":[]},'
        '{"id":"2","text":"two","evidence_track_ids":[]},'
        '{"id":"3","text":"BETTER!","evidence_track_ids":["anchor","large-v3-turbo"]}'
        ']}'
    )
    result = ASRConsensusService(client, ConsensusConfig(scene_gap_seconds=30)).consensus([anchor, aux])
    assert result.segments[-1].text == "BETTER!"
    assert result.summary["track_health"]["large-v3-turbo"]["degraded"] is True
    prompt = json.loads(client.calls[0][0])
    aux_payload = next(item for item in prompt["tracks"] if item["track_id"] == "large-v3-turbo")
    assert [cue["text"] for cue in aux_payload["cues"]] == ["better"]


def test_bad_auxiliary_window_is_excluded_from_prompt():
    anchor = track("anchor", [(0, 1, "one"), (3, 4, "two")])
    aux = track("aux", [(0, 1, "LOOP"), (1.1, 2.1, "LOOP"), (3, 4, "two")])
    client = FakeCompletion(
        '{"items":['
        '{"id":"1","text":"ONE!","evidence_track_ids":["anchor","aux"]},'
        '{"id":"2","text":"two","evidence_track_ids":[]}'
        ']}'
    )
    result = ASRConsensusService(client, ConsensusConfig(scene_gap_seconds=30)).consensus([anchor, aux])
    assert result.segments[0].text == "one"
    prompt = json.loads(client.calls[0][0])
    aux_payload = next(item for item in prompt["tracks"] if item["track_id"] == "aux")
    assert all(cue["text"] != "LOOP" for cue in aux_payload["cues"])
    assert [cue["text"] for cue in aux_payload["cues"]] == ["two"]


def test_anchor_only_evidence_cannot_rewrite_anchor_text():
    anchor = track("anchor", [(0, 1, "hello")])
    aux = track("aux", [(0, 1, "unrelated")])
    client = FakeCompletion('{"items":[{"id":"1","text":"rewritten","evidence_track_ids":["anchor"]}]}')
    result = ASRConsensusService(client).consensus([anchor, aux])
    assert result.segments[0].text == "hello"


def test_correlated_same_family_track_cannot_authorize_rewrite():
    anchor = ASRTrack("anchor", "sensevoice", "same-model", [(0, 1, "garbled")], {}, "ja", track_id="anchor")
    correlated = ASRTrack("auto", "sensevoice", "same-model", [(0, 1, "replacement")], {}, "ja", track_id="auto")
    client = FakeCompletion(
        '{"items":[{"id":"1","text":"replacement","evidence_track_ids":["auto"]}]}'
    )
    result = ASRConsensusService(client).consensus([anchor, correlated], anchor_id="anchor")
    assert result.segments[0].text == "garbled"
    prompt = json.loads(client.calls[0][0])
    auto = next(item for item in prompt["tracks"] if item["track_id"] == "auto")
    assert auto["independent_from_anchor"] is False


def test_bounded_timestamp_drift_can_support_rewrite_but_far_cue_cannot():
    anchor = track("anchor", [(10, 11, "garbled")])
    near = track("near", [(8.5, 9.2, "correct")])
    far = track("far", [(5, 6, "invented")])
    accepted_client = FakeCompletion(
        '{"items":[{"id":"1","text":"correct","evidence_track_ids":["near"]}]}'
    )
    accepted = ASRConsensusService(
        accepted_client,
        ConsensusConfig(evidence_time_tolerance_seconds=2.0),
    ).consensus([anchor, near, far])
    assert accepted.segments[0].text == "correct"
    prompt = json.loads(accepted_client.calls[0][0])
    aligned = prompt["anchor_evidence"][0]
    assert aligned["anchor_id"] == "1"
    assert aligned["candidate_tracks"] == [
        {"cue_ids": ["1"], "track_id": "near"}
    ]

    rejected = ASRConsensusService(
        FakeCompletion(
            '{"items":[{"id":"1","text":"invented","evidence_track_ids":["far"]}]}'
        ),
        ConsensusConfig(evidence_time_tolerance_seconds=2.0),
    ).consensus([anchor, near, far])
    assert rejected.segments[0].text == "garbled"


def test_unhealthy_requested_anchor_switches_to_healthy_candidate():
    bad_anchor = track("bad-anchor", [(0, 1, "x" * 20)] * 8)
    healthy = track("healthy", [(0, 1, "hello")])
    result = ASRConsensusService().consensus([bad_anchor, healthy], anchor_track_id="bad-anchor")
    assert result.summary["anchor_track_id"] == "healthy"
    assert result.summary["track_health"]["bad-anchor"]["usable"] is False


def test_full_scope_sends_all_tracks_once_and_applies_supported_delta():
    anchor = ASRTrack("primary", "sensevoice", "model-a", [(0, 1, "garbled"), (10, 11, "keep")], track_id="primary")
    related = ASRTrack("auto", "sensevoice", "model-a", [(0, 1, "garbled"), (10, 11, "keep")], track_id="auto")
    independent = ASRTrack("whisper", "whisperx", "model-b", [(0, 1, "correct"), (10, 11, "keep")], track_id="independent")
    client = FakeCompletion('{"changes":[{"id":"1","text":"correct"}]}')
    result = ASRConsensusService(
        client,
        ConsensusConfig(request_scope="full", max_window_cues=1, scene_gap_seconds=1),
    ).consensus([anchor, related, independent], anchor_id="primary", content_profile="jav")

    assert [item.text for item in result.segments] == ["correct", "keep"]
    assert len(client.calls) == 1
    request = json.loads(client.calls[0][0])
    assert [item["track_id"] for item in request["tracks"]] == ["primary", "auto", "independent"]
    assert all(len(item["cues"]) == 2 for item in request["tracks"])
    assert "adult-video dialogue" in client.calls[0][1]
    assert client.last_options["thinking"] == "enabled"
    assert client.last_options["reasoning_effort"] == "max"
    assert client.last_options["response_format"] == {"type": "json_object"}
    assert result.summary["completion_requests"] == 1
    assert result.summary["request_scope"] == "full"


def test_full_scope_general_prompt_and_jav_cache_identity_are_isolated(tmp_path: Path):
    anchor, aux = base_tracks()
    general = FakeCompletion('{"changes":[]}')
    ASRConsensusService(general, ConsensusConfig(request_scope="full", cache_dir=tmp_path)).consensus(
        [anchor, aux], content_profile="general", media_fingerprint="same"
    )
    jav = FakeCompletion('{"changes":[]}')
    ASRConsensusService(jav, ConsensusConfig(request_scope="full", cache_dir=tmp_path)).consensus(
        [anchor, aux], content_profile="jav", media_fingerprint="same"
    )

    assert "adult-video dialogue" not in general.calls[0][1]
    assert "adult-video dialogue" in jav.calls[0][1]
    assert len(list(tmp_path.glob("*.json"))) == 2

    cached_client = FakeCompletion('{"changes":[]}')
    cached = ASRConsensusService(
        cached_client,
        ConsensusConfig(request_scope="full", cache_dir=tmp_path),
    ).consensus([anchor, aux], content_profile="general", media_fingerprint="same")
    assert cached.summary["cache_hit"] is True
    assert cached.summary["completion_requests"] == 0
    assert not cached_client.calls


def test_full_scope_rejects_neighbor_copy_and_over_budget_without_extra_request():
    anchor = track("anchor", [(0, 1, "bad"), (1.1, 2.1, "next")])
    aux = track("aux", [(0, 1, "next"), (1.1, 2.1, "later")])
    client = FakeCompletion('{"changes":[{"id":"1","text":"next"}]}')
    result = ASRConsensusService(client, ConsensusConfig(request_scope="full")).consensus([anchor, aux])
    assert [item.text for item in result.segments] == ["bad", "next"]
    assert len(client.calls) == 1

    blocked = FakeCompletion('{"changes":[]}')
    fallback = ASRConsensusService(
        blocked,
        ConsensusConfig(request_scope="full", full_max_input_chars=10),
    ).consensus([anchor, aux])
    assert not blocked.calls
    assert fallback.summary["completion_requests"] == 0
    assert [item.text for item in fallback.segments] == ["bad", "next"]
    assert any("completion 失败" in warning for warning in fallback.warnings)
