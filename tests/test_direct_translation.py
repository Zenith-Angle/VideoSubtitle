import json
from dataclasses import replace
import pytest

from video_subtitle.domain.models import SubtitleSegment
from video_subtitle.infra.completion_clients import CompletionResponse
from video_subtitle.infra.errors import AgentNeedsAttention, ProviderUnavailableError, TranslationInterrupted
from video_subtitle.infra.models import AsrTranscript, AsrSegment
from video_subtitle.services.batch_translator import BatchTranslator
from video_subtitle.services.cue_builder import CueBuilder
from video_subtitle.services.speech_cache import SpeechCache


class Service:
    def __init__(self, behavior=None):
        self.calls = []
        self.behavior = behavior

    def complete(self, prompt, **kwargs):
        data = json.loads(prompt)
        self.calls.append(data)
        if self.behavior:
            return self.behavior(self, data)
        return CompletionResponse(json.dumps({"cues": [{"id": c["id"], "text": "译文"} for c in reversed(data["core"])]}), "test", "model", finish_reason="stop")


def units(n=6):
    return [SubtitleSegment(i, i * 2, i * 2 + 1, "speech", "en") for i in range(1, n + 1)]


def run(service, tmp_path, source=None, config=None, gate=lambda: None, **kwargs):
    translator = BatchTranslator({"translation": {"batch_size": 2}, **(config or {})}, service)
    result = translator.translate(source or units(), checkpoint_dir=tmp_path, check_interrupt=gate, **kwargs)
    return translator, result


def test_one_pass_restores_global_ids_and_preserves_evidence(tmp_path):
    service = Service()
    source = units()
    before = [replace(s) for s in source]
    translator, result = run(service, tmp_path, source)
    assert len(service.calls) == 3
    assert [c["id"] for c in result.document["cues"]] == list(range(1, 7))
    assert [(s.start, s.end) for s in result.segments] == [(s.start, s.end) for s in source]
    assert all(s.translation == "译文" for s in result.segments)
    assert source == before
    assert translator.agent_summary["ready"] == 6


def test_replay_uses_no_service_requests_and_invalidates_context_settings(tmp_path):
    first = Service()
    run(first, tmp_path)
    replay = Service(lambda *_: pytest.fail("cache replay must not contact service"))
    _, result = run(replay, tmp_path)
    assert result.completion_requests == 0
    next_service = Service()
    run(next_service, tmp_path, config={"translation": {"batch_size": 2, "instructions": "new instruction"}})
    assert len(next_service.calls) == 3


def test_complete_cache_can_be_replayed_without_a_configured_completion_client(tmp_path):
    run(Service(), tmp_path)
    translator = BatchTranslator({'translation': {'batch_size': 2}})
    assert not translator.completion_client.clients
    result = translator.translate(units(), checkpoint_dir=tmp_path, check_interrupt=lambda: None)
    assert result.completion_requests == 0
    assert len(result.segments) == 6


def test_partial_response_keeps_valid_subset_and_retries_only_missing(tmp_path):
    def response(service, data):
        chosen = data["core"][:1] if len(service.calls) == 1 else data["core"]
        return CompletionResponse(json.dumps({"cues": [{"id": c["id"], "text": "译文"} for c in chosen]}), "test", "model")
    service = Service(response)
    _, result = run(service, tmp_path, units(2))
    assert [c["id"] for c in service.calls[1]["core"]] == [2]
    assert len(result.segments) == 2


def test_service_failure_keeps_previous_batches_and_resume_only_unfinished(tmp_path):
    def response(service, data):
        if len(service.calls) == 2:
            raise ProviderUnavailableError("offline")
        return CompletionResponse(json.dumps({"cues": [{"id": c["id"], "text": "译文"} for c in data["core"]]}), "test", "model")
    service = Service(response)
    with pytest.raises(AgentNeedsAttention) as error:
        run(service, tmp_path)
    assert error.value.summary["ready"] == 2
    assert len(service.calls) == 2  # network failure never fans out into per-cue retries
    recovery = Service()
    _, result = run(recovery, tmp_path)
    assert len(recovery.calls) == 2
    assert recovery.calls[0]["core"][0]["id"] == 3
    assert len(result.segments) == 6


def test_malformed_output_has_bounded_retries_and_never_publishes_ready(tmp_path):
    service = Service(lambda *_: CompletionResponse('{"cues":[]}', "test", "model"))
    with pytest.raises(AgentNeedsAttention) as error:
        run(service, tmp_path, units(2))
    assert error.value.summary["ready"] == 0
    assert len(service.calls) == 5


def test_duplicate_id_is_not_accepted_but_other_valid_result_is_saved(tmp_path):
    service = Service(lambda _, data: CompletionResponse(json.dumps({"cues": [
        {"id": 1, "text": "a"}, {"id": 1, "text": "b"}, {"id": 2, "text": "valid"}]}), "test", "model"))
    with pytest.raises(AgentNeedsAttention) as error:
        run(service, tmp_path, units(2))
    assert error.value.summary["ready"] == 1
    assert all(c["id"] != 2 for data in service.calls[1:] for c in data["core"])


def test_pause_cancel_boundary_does_not_start_next_request(tmp_path):
    service = Service()
    def gate():
        if service.calls:
            raise TranslationInterrupted("cancel")
    with pytest.raises(TranslationInterrupted):
        run(service, tmp_path, gate=gate)
    assert len(service.calls) == 1


def test_neighbors_are_read_only_and_long_scene_gap_excludes_context(tmp_path):
    source = units(4)
    source[2].start, source[2].end = 200, 201
    source[3].start, source[3].end = 202, 203
    service = Service()
    run(service, tmp_path, source)
    assert service.calls[0]["context_after"] == []
    assert service.calls[1]["context_before"] == []


def test_word_pause_and_sentence_boundaries_keep_source_mapping():
    transcript = AsrTranscript("ja", 30, [AsrSegment(0, 12, "evidence", words=[
        {"start": 0, "end": .4, "word": "はい。"},
        {"start": 1, "end": 2, "word": "次の"},
        {"start": 2, "end": 3, "word": "言葉"},
        {"start": 10, "end": 11, "word": "はい。"}])], "test", "model")
    built = CueBuilder().from_transcript(transcript)
    assert [s.text for s in built] == ["はい。", "次の言葉", "はい。"]
    assert [(s.start, s.end) for s in built] == [(0, .4), (1, 3), (10, 11)]
    assert all(s.source_ids == (1,) for s in built)


def test_japanese_compound_is_not_split_at_a_brief_alignment_pause():
    transcript = AsrTranscript("ja", 20, [AsrSegment(6, 14, "地球外生命体", words=[
        {"start": 6, "end": 8.7, "word": "地"},
        {"start": 9.9, "end": 13.3, "word": "球外生命体"}])], "test", "model")
    source = CueBuilder().from_transcript(transcript)
    assert len(source) == 1
    assert source[0].text == "地球外生命体"


def test_zero_timed_word_does_not_join_previous_scene_or_lose_provenance():
    transcript = AsrTranscript('ja', 30, [AsrSegment(0, 1, 'first'),
        AsrSegment(20, 21, '!', words=[{'start': 20, 'end': 20, 'word': '!'}])], 'test', 'model')
    source = CueBuilder().from_transcript(transcript)
    assert [s.text for s in source] == ['first', '!']
    assert [s.source_ids for s in source] == [(1,), (2,)]
    assert source[1].start == 20


def test_display_pages_use_word_boundaries_and_do_not_drop_translation():
    text = "这是一段完整句子的翻译，需要在实际词时间边界切分，所有文字都保留。"
    source = SubtitleSegment(1, 0, 8, "source", translation=text,
        timing_spans=tuple((i, i + .8) for i in range(8)))
    pages = CueBuilder(line_chars=8).display([source], translated=True)
    assert len(pages) > 1
    assert "".join(s.text.replace("\n", "") for s in pages) == text
    assert all(a.end <= b.start for a, b in zip(pages, pages[1:]))
    assert all(s.start in range(8) for s in pages)
    assert all(s.text.count("\n") < 2 for s in pages)


def test_short_caption_reading_extension_stays_before_next_speech():
    source = [SubtitleSegment(1, 0, .1, "あ", translation="啊", timing_spans=((0, .1),)),
              SubtitleSegment(2, 1, 2, "はい", translation="好的", timing_spans=((1, 2),))]
    output = CueBuilder().display(source, translated=True)
    assert output[0].end == .6
    assert output[0].end < output[1].start
    assert source[0].end == .1


def test_readable_display_merges_only_tiny_tail_of_same_asr_evidence():
    source = [SubtitleSegment(1, 0, 2, "source", translation="啊…", source_ids=(8,), timing_spans=((0, 2),)),
              SubtitleSegment(2, 2, 2.02, "source", translation="啊啊……", source_ids=(8,), timing_spans=((2, 2.02),))]
    result = CueBuilder().display(source, translated=True)
    assert len(result) == 1
    assert result[0].text == "啊…啊啊……"
    assert result[0].end == 2.02
    source[1].source_ids = (9,)
    assert len(CueBuilder().display(source, translated=True)) == 2


def test_wrapping_never_deletes_words_or_changes_timestamps():
    source = units(1)[0]
    source.translation = "这是一段需要换行的字幕，所有文本都必须保留。"
    output = CueBuilder(line_chars=8).display([source], translated=True)[0]
    assert output.text.replace("\n", "") == source.translation
    assert (output.start, output.end) == (source.start, source.end)


def test_srt_input_keeps_overlapping_speaker_cues():
    source = [SubtitleSegment(1, 0, 2, "speaker one"), SubtitleSegment(2, 1, 3, "speaker two")]
    assert CueBuilder().from_subtitles(source) == source


def test_speech_cache_requires_source_and_asr_identity_and_readback_integrity(tmp_path):
    media = tmp_path / "media.wav"
    media.write_bytes(b"original")
    cache = SpeechCache(tmp_path / "cache", media, {"model": "a"}, lambda: None)
    transcript = AsrTranscript("ja", 10, [AsrSegment(1, 2, "hello")], "test", "a")
    cache.write(transcript)
    assert cache.read() == transcript
    assert SpeechCache(tmp_path / "cache", media, {"model": "b"}, lambda: None).read() is None
    record = json.loads(cache.path.read_text(encoding="utf-8"))
    record["transcript"]["segments"][0]["text"] = "corrupted"
    cache.path.write_text(json.dumps(record), encoding="utf-8")
    assert cache.read() is None
