from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from video_subtitle.services.audio_service import AudioService


def test_prepare_audio_transcodes_without_video_stream_flag(monkeypatch, config_manager, tmp_path) -> None:
    source = tmp_path / "voice.mp3"
    source.write_bytes(b"demo")
    commands: list[list[str]] = []

    def fake_run(self, cmd):
        commands.append(cmd)
        output = Path(cmd[-1])
        output.write_bytes(b"wav")
        return SimpleNamespace(stdout="")

    monkeypatch.setattr(AudioService, "_run_media_probe", fake_run)

    output = AudioService(config_manager).prepare_audio(source)

    assert output.exists()
    assert "-vn" not in commands[0]
    assert commands[0][-7:] == ["-ac", "1", "-ar", "16000", "-f", "wav", str(output)]


def test_extract_audio_keeps_video_probe_and_drops_video_stream(monkeypatch, config_manager, tmp_path) -> None:
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"demo")
    commands: list[list[str]] = []

    def fake_run(self, cmd):
        commands.append(cmd)
        if "-select_streams" in cmd:
            return SimpleNamespace(stdout='{"streams":[{"index":0}]}')
        output = Path(cmd[-1])
        output.write_bytes(b"wav")
        return SimpleNamespace(stdout="")

    monkeypatch.setattr(AudioService, "_run_media_probe", fake_run)

    output = AudioService(config_manager).extract_audio(source)

    assert output.exists()
    assert "-select_streams" in commands[0]
    assert "-vn" in commands[1]
