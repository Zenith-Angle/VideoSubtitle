from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import run_full_asr_benchmark as runner
from video_subtitle.domain.models import SubtitleSegment


class FakeAudio:
    def __init__(self, path: Path):
        self.path = path
        self.calls: list[Path] = []

    def prepare_audio(self, path: Path, progress_callback=None) -> Path:
        self.calls.append(path)
        return self.path

    def extract_audio(self, path: Path, progress_callback=None) -> Path:
        self.calls.append(path)
        return self.path


class FakeAsr:
    def __init__(self, segments: list[SubtitleSegment] | None = None):
        self.segments = segments or [SubtitleSegment(1, 0.1, 0.9, "秘密の台詞", "ja")]
        self.calls: list[dict] = []

    def transcribe(self, audio_path, progress_callback=None, asr_config_override=None):
        self.calls.append({"audio_path": Path(audio_path), "override": asr_config_override})
        return self.segments


@pytest.fixture
def cache_workspace(tmp_path: Path) -> tuple[Path, Path, Path]:
    cache = tmp_path / "cache"
    cache.mkdir()
    media = cache / "private source 名称.mp4"
    media.write_bytes(b"private-media")
    audio = tmp_path / "prepared.wav"
    audio.write_bytes(b"wav")
    return tmp_path, media, audio


def test_help_lists_full_media_options() -> None:
    result = subprocess.run(
        [sys.executable, str(Path(runner.__file__)), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "--input" in result.stdout
    assert "--output-dir" in result.stdout
    assert "--preset" in result.stdout
    assert "--force" in result.stdout
    assert "large-v3-turbo" in result.stdout


def test_input_and_output_are_strictly_contained_in_cache(cache_workspace) -> None:
    repo, media, audio = cache_workspace
    fake_audio = FakeAudio(audio)
    fake_asr = FakeAsr()
    assert runner.run_benchmark(media, repo / "outside-output", preset="large-v3-turbo", repo_root=repo, audio_service=fake_audio, asr_service=fake_asr) == 1
    assert runner.run_benchmark(repo / "outside.mp4", repo / "cache" / "run2", preset="large-v3-turbo", repo_root=repo, audio_service=fake_audio, asr_service=fake_asr) == 1


def test_writes_raw_srt_and_redacted_summary_without_translation(cache_workspace, monkeypatch) -> None:
    repo, media, audio = cache_workspace
    fake_audio = FakeAudio(audio)
    fake_asr = FakeAsr(
        [
            SubtitleSegment(1, 0.1, 1.0, "秘密の台詞", "ja"),
            SubtitleSegment(2, 0.8, 2.0, "秘密の台詞", "ja"),
            SubtitleSegment(3, -1.0, 0.4, "invalid", "ja"),
        ]
    )
    monkeypatch.setattr(runner, "_probe_duration_safe", lambda *_args: 3.0)

    output = repo / "cache" / "full-run"
    assert runner.run_benchmark(media, output, preset="sensevoice-optimized", language="ja", repo_root=repo, audio_service=fake_audio, asr_service=fake_asr) == 0
    srt = (output / "original.srt").read_text(encoding="utf-8")
    summary_text = (output / "summary.json").read_text(encoding="utf-8")
    summary = json.loads(summary_text)

    assert "秘密の台詞" in srt
    assert summary["translation_enabled"] is False
    assert summary["llm_fallback"] is False
    assert summary["provider"] == "sensevoice"
    assert summary["metrics"]["invalid_timestamps"] == 1
    assert summary["metrics"]["overlaps"] == 1
    assert summary["metrics"]["repetition"]["adjacent_duplicate_cues"] == 1
    assert "秘密の台詞" not in summary_text
    assert str(media) not in summary_text
    assert fake_asr.calls[0]["override"] == {"preset": "sensevoice-optimized", "language": "ja"}


def test_metrics_union_and_srt_ids_are_consistent() -> None:
    segments = runner._normalise_segments(
        [
            {"start": 0.0, "end": 1.0, "text": "a"},
            {"start": 1.0, "end": 2.0, "text": ""},
            {"start": 2.0, "end": 3.0, "text": "b"},
            {"start": 2.5, "end": 4.0, "text": "c"},
        ]
    )
    metrics = runner._metrics(segments, 4.0)
    rendered = runner._render_srt(segments)

    assert metrics["cue_count"] == 3
    assert metrics["coverage_proxy"] == 0.75
    assert rendered.startswith("1\n")
    assert "\n2\n" in rendered
    assert "\n3\n" in rendered
    assert "\n4\n" not in rendered


def test_resume_requires_matching_hash_and_force_replaces_outputs(cache_workspace, monkeypatch) -> None:
    repo, media, audio = cache_workspace
    monkeypatch.setattr(runner, "_probe_duration_safe", lambda *_args: 1.0)
    output = repo / "cache" / "resume"
    first_asr = FakeAsr()
    assert runner.run_benchmark(media, output, preset="large-v3-turbo", repo_root=repo, audio_service=FakeAudio(audio), asr_service=first_asr) == 0

    second_asr = FakeAsr([SubtitleSegment(1, 0.0, 0.5, "second", "ja")])
    assert runner.run_benchmark(media, output, preset="large-v3-turbo", repo_root=repo, audio_service=FakeAudio(audio), asr_service=second_asr) == 0
    assert second_asr.calls == []

    media.write_bytes(b"changed-media")
    assert runner.run_benchmark(media, output, preset="large-v3-turbo", repo_root=repo, audio_service=FakeAudio(audio), asr_service=second_asr) == 1
    assert runner.run_benchmark(media, output, preset="large-v3-turbo", force=True, repo_root=repo, audio_service=FakeAudio(audio), asr_service=second_asr) == 0
    assert "second" in (output / "original.srt").read_text(encoding="utf-8")


def test_failures_are_classified_without_exception_text(cache_workspace, monkeypatch) -> None:
    repo, media, audio = cache_workspace
    output = repo / "cache" / "errors"
    monkeypatch.setattr(runner, "_probe_duration_safe", lambda *_args: 1.0)

    class FailingAsr(FakeAsr):
        def transcribe(self, *args, **kwargs):
            raise RuntimeError(f"private transcript path: {media}")

    assert runner.run_benchmark(media, output, preset="large-v3-turbo", repo_root=repo, audio_service=FakeAudio(audio), asr_service=FailingAsr()) == 1
    summary_text = (output / "summary.json").read_text(encoding="utf-8")
    summary = json.loads(summary_text)
    assert summary["status"] == "failed"
    assert summary["errors_by_class"] == {"RuntimeError": 1}
    assert str(media) not in summary_text
    assert "private transcript path" not in summary_text
