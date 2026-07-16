from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from video_subtitle.services.audio_service import AudioService


def test_media_probe_hides_console_window_on_windows(monkeypatch, config_manager) -> None:
    captured: dict[str, object] = {}

    class Process:
        returncode = 0

        def poll(self):
            return 0

        def communicate(self, timeout=None):
            return "ok", ""

    def fake_popen(cmd, **kwargs):
        captured.update(kwargs)
        return Process()

    monkeypatch.setattr("video_subtitle.services.audio_service.os.name", "nt")
    monkeypatch.setattr("video_subtitle.services.audio_service.subprocess.CREATE_NO_WINDOW", 0x08000000, raising=False)
    monkeypatch.setattr("video_subtitle.services.audio_service.subprocess.Popen", fake_popen)

    result = AudioService(config_manager)._run_media_probe(["ffprobe", "demo.wav"])

    assert result.stdout == "ok"
    assert captured["creationflags"] == 0x08000000


def test_media_probe_drains_stderr_larger_than_pipe_capacity(config_manager) -> None:
    result = AudioService(config_manager)._run_media_probe(
        [sys.executable, "-c", "import sys; sys.stderr.write('x' * 262144); print('ok')"]
    )

    assert result.stdout.strip() == "ok"
    assert len(result.stderr) == 262144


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
