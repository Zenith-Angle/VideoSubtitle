from __future__ import annotations

import pytest

from video_subtitle.infra.asr_providers import SenseVoiceProvider, _split_words_by_time
from video_subtitle.infra.model_assets import ASR_PRESET_ORDER, check_all_model_assets, check_model_asset
from video_subtitle.infra.models import AsrOptions


def test_model_asset_missing_is_reported(tmp_path) -> None:
    status = check_model_asset(tmp_path, "large-v3-turbo")
    assert status.available is False
    assert status.missing_files


@pytest.mark.parametrize("removed_name", ["medium", "small", "base", "tiny"])
def test_removed_faster_whisper_weights_are_not_model_specs(tmp_path, removed_name: str) -> None:
    with pytest.raises(Exception):
        check_model_asset(tmp_path, removed_name)


def test_model_listing_contains_registered_asr_presets_and_translation_models(tmp_path) -> None:
    statuses = check_all_model_assets(tmp_path)
    names = [status.name for status in statuses]

    assert names[:len(ASR_PRESET_ORDER)] == list(ASR_PRESET_ORDER)
    assert not {"medium", "small", "base", "tiny"} & set(names)
    assert "nllb-200-distilled-600m-ct2" in names
    assert "opus-mt-ja-zh-ct2" in names


def test_sensevoice_reports_audio_time_progress(monkeypatch, tmp_path) -> None:
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"fake")
    calls: list[tuple[int, str, dict | None]] = []

    class FakeModel:
        def generate(self, **kwargs):
            return [{"text": "你好", "value": [0, 1000]}]

    provider = SenseVoiceProvider(tmp_path)
    monkeypatch.setattr(provider, "_load_model", lambda: FakeModel())
    monkeypatch.setattr("video_subtitle.infra.asr_providers._probe_audio_duration", lambda _audio: 90.0)
    monkeypatch.setattr(
        "video_subtitle.infra.asr_providers._split_audio_for_progress",
        lambda _audio, _chunk_seconds: [
            (_audio, 0.0, 30.0, False),
            (_audio, 30.0, 60.0, False),
            (_audio, 60.0, 90.0, False),
        ],
    )

    transcript = provider.transcribe(
        audio,
        AsrOptions(model_name="sensevoice", progress_callback=lambda pct, detail, extra=None: calls.append((pct, detail, extra))),
    )

    assert transcript.duration == 90.0
    assert [call[2]["processed_seconds"] for call in calls if call[2] and call[0] < 100] == [0.0, 30.0, 30.0, 60.0, 60.0, 90.0]
    assert calls[-1][0] == 100


def test_sensevoice_clamps_model_timestamps_to_audio_chunk(monkeypatch, tmp_path) -> None:
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"fake")
    observed_chunk_seconds: list[float] = []

    class FakeModel:
        def generate(self, **kwargs):
            return [{"text": "test", "words": ["test"], "timestamp": [[29_600, 30_100]]}]

    provider = SenseVoiceProvider(tmp_path)
    monkeypatch.setattr(provider, "_load_model", lambda: FakeModel())
    monkeypatch.setattr("video_subtitle.infra.asr_providers._probe_audio_duration", lambda _audio: 30.0)

    def fake_split(_audio, chunk_seconds):
        observed_chunk_seconds.append(chunk_seconds)
        return [(_audio, 0.0, 30.0, False)]

    monkeypatch.setattr("video_subtitle.infra.asr_providers._split_audio_for_progress", fake_split)

    transcript = provider.transcribe(
        audio,
        AsrOptions(model_name="sensevoice", language="ja", extra={"progress_chunk_seconds": 300}),
    )

    assert observed_chunk_seconds == [300.0]
    assert [(item.start, item.end) for item in transcript.segments] == [(29.6, 30.0)]
    assert transcript.language == "ja"


def test_sensevoice_preserves_short_token_timestamp_instead_of_forcing_overlap() -> None:
    segments = _split_words_by_time(
        ["a。", "b。"],
        [[0, 200], [250, 450]],
    )

    assert [(item.start, item.end) for item in segments] == [(0.0, 0.2), (0.25, 0.45)]


def test_sensevoice_word_timestamps_keep_english_word_boundaries():
    segments = _split_words_by_time(["Please", "wait", "for", "the", "doctor", "."],
                                   [[i*150, (i+1)*150] for i in range(6)])
    assert segments[0].text == "Please wait for the doctor."
    assert (segments[0].start, segments[0].end) == (0, .9)
    japanese = _split_words_by_time(["こ", "れ", "は", "猫", "。"], [[i*100,(i+1)*100] for i in range(5)])
    assert japanese[0].text == "これは猫。"


def test_full_whisper_model_is_available_only_with_complete_local_assets(tmp_path):
    from video_subtitle.infra.model_assets import check_asr_preset_asset, resolve_asr_preset
    root = tmp_path / 'large-v3'; root.mkdir()
    assert not check_asr_preset_asset(tmp_path, 'large-v3').available
    for name in ['model.bin', 'config.json', 'tokenizer.json']:
        (root / name).write_bytes(b'model')
    assert check_asr_preset_asset(tmp_path, 'large-v3').available
    assert resolve_asr_preset(engine='faster-whisper', model='large-v3').model_name == 'large-v3'
