from __future__ import annotations

from pathlib import Path

from video_subtitle.infra.models import AsrSegment, AsrTranscript
from video_subtitle.services.asr_service import ASRService


class FakeConfig:
    def get(self):
        return {
            "asr": {
                "preset": "sensevoice-optimized",
                "language": "ja",
                "device": "cpu",
                "compute_type": "int8",
            }
        }

    def model_dir(self) -> Path:
        return Path("models")


class FakeProvider:
    def __init__(self) -> None:
        self.closed = False

    def transcribe(self, _audio_path, _options):
        return AsrTranscript(
            language="ja",
            duration=1.0,
            segments=[AsrSegment(0.0, 1.0, "test")],
            provider="sensevoice",
            model_name="sensevoice",
            metadata={"timestamp_segments": 1},
        )

    def close(self) -> None:
        self.closed = True


def test_transcribe_transcript_preserves_provider_metadata(monkeypatch, tmp_path) -> None:
    service = ASRService(FakeConfig())
    provider = FakeProvider()
    monkeypatch.setattr(service, "_provider", lambda _engine, _model: provider)

    transcript = service.transcribe_transcript(tmp_path / "audio.wav")
    segments = service.transcribe(tmp_path / "audio.wav")

    assert transcript.metadata == {"timestamp_segments": 1}
    assert [(item.text, item.language) for item in segments] == [("test", "ja")]


def test_release_provider_closes_and_evicts_cached_provider() -> None:
    service = ASRService(FakeConfig())
    provider = FakeProvider()
    service._providers[("sensevoice", "sensevoice")] = provider

    service.release_provider({"preset": "sensevoice-optimized"})

    assert provider.closed is True
    assert service._providers == {}


def test_auto_language_is_inferred_from_transcript_script(monkeypatch, tmp_path) -> None:
    service = ASRService(FakeConfig())
    provider = FakeProvider()
    monkeypatch.setattr(
        provider,
        "transcribe",
        lambda _path, _options: AsrTranscript(
            language="auto",
            duration=1.0,
            segments=[AsrSegment(0.0, 1.0, "これは日本語です")],
            provider="sensevoice",
            model_name="sensevoice",
        ),
    )
    monkeypatch.setattr(service, "_provider", lambda _engine, _model: provider)

    transcript = service.transcribe_transcript(tmp_path / "audio.wav")

    assert transcript.language == "ja"


def test_transcribe_passes_segment_callback_to_provider(monkeypatch, tmp_path) -> None:
    service = ASRService(FakeConfig())
    provider = FakeProvider()
    captured = []

    def transcribe(_path, options):
        captured.append(options.segment_callback)
        return AsrTranscript(
            language="ja",
            duration=1.0,
            segments=[AsrSegment(0.0, 1.0, "test")],
            provider="sensevoice",
            model_name="sensevoice",
        )

    provider.transcribe = transcribe
    monkeypatch.setattr(service, "_provider", lambda _engine, _model: provider)
    callback = lambda _segments, _start, _end: None

    service.transcribe_transcript(tmp_path / "audio.wav", segment_callback=callback)

    assert captured == [callback]
