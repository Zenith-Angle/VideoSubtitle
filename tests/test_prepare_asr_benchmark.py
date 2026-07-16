from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.prepare_asr_benchmark import (
    BenchmarkError,
    Clip,
    default_clips,
    parse_clip_spec,
    prepare_benchmark,
    validate_clips,
    validate_output_dir,
)


def test_clip_parser_and_label_validation() -> None:
    assert parse_clip_spec("dialogue-a:1.25:3.5") == Clip("dialogue-a", 1.25, 3.5)
    for value in ("bad label:0:1", "-bad:0:1", "a:1:1", "a:nan:2", "a:0:inf", "a:0"):
        with pytest.raises(BenchmarkError):
            parse_clip_spec(value)


def test_clip_overlap_and_duration_validation() -> None:
    clips = [Clip("a", 0, 1), Clip("b", 1, 2)]
    assert validate_clips(clips, 2) == clips
    with pytest.raises(BenchmarkError):
        validate_clips([Clip("a", 0, 1), Clip("b", 0.5, 2)], 2)
    with pytest.raises(BenchmarkError):
        validate_clips([Clip("a", 0, 3)], 2)
    with pytest.raises(BenchmarkError):
        validate_clips([Clip("a", 0, 1), Clip("a", 1, 2)], 2)


def test_default_clips_are_short_and_spread_across_media() -> None:
    clips = default_clips(2700)

    assert [clip.label for clip in clips] == ["opening", "dialogue-a", "dialogue-b", "late"]
    assert all(clip.duration == 30 for clip in clips)
    assert clips[0].start < clips[1].start < clips[2].start < clips[3].start
    assert validate_clips(clips, 2700) == clips


def test_output_dir_is_strictly_contained_in_repo_cache(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    cache = repo / "cache"
    cache.mkdir(parents=True)
    assert validate_output_dir(cache / "nested", repo_root=repo) == (cache / "nested").resolve()
    with pytest.raises(BenchmarkError):
        validate_output_dir(cache, repo_root=repo)
    with pytest.raises(BenchmarkError):
        validate_output_dir(tmp_path / "outside", repo_root=repo)
    escape = cache / "escape"
    try:
        escape.symlink_to(tmp_path / "outside", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("directory symlinks are unavailable")
    with pytest.raises(BenchmarkError):
        validate_output_dir(escape / "child", repo_root=repo)

    cache_link_repo = tmp_path / "repo-with-cache-link"
    cache_link_repo.mkdir()
    try:
        (cache_link_repo / "cache").symlink_to(tmp_path / "outside-cache", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("directory symlinks are unavailable")
    with pytest.raises(BenchmarkError):
        validate_output_dir(cache_link_repo / "cache" / "fixture", repo_root=cache_link_repo)


def _fake_media_tools(monkeypatch: pytest.MonkeyPatch, duration: float = 8.0) -> list[list[str]]:
    calls: list[list[str]] = []

    def fake_run(command, **kwargs):
        calls.append(list(command))
        assert kwargs.get("shell") is False
        if "-show_entries" in command:
            return SimpleNamespace(stdout=f"{duration}\n", stderr="")
        if len(command) > 1 and command[1] == "-version":
            return SimpleNamespace(stdout=f"{command[0]} version test\n", stderr="")
        if command and command[0] == "git":
            return SimpleNamespace(stdout="a" * 40 + "\n", stderr="")
        output = Path(command[-1])
        output.write_bytes(b"RIFF fixture")
        return SimpleNamespace(stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    return calls


def test_manifest_redacts_source_path_and_uses_atomic_fixture_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    (repo / "cache").mkdir(parents=True)
    video = tmp_path / "private_user" / "sensitive_title.mkv"
    video.parent.mkdir()
    video.write_bytes(b"video bytes")
    calls = _fake_media_tools(monkeypatch)
    output = repo / "cache" / "fixture"

    manifest = prepare_benchmark(
        video,
        output,
        clips=[Clip("opening", 0, 2)],
        ffmpeg="fake-ffmpeg",
        ffprobe="fake-ffprobe",
        repo_root=repo,
    )
    serialized = json.dumps(manifest, ensure_ascii=True)
    assert "sensitive_title" not in serialized
    assert "private_user" not in serialized
    assert (output / "opening.wav").read_bytes() == b"RIFF fixture"
    assert json.loads((output / "manifest.json").read_text(encoding="utf-8")) == manifest
    assert any(call[0] == "fake-ffmpeg" for call in calls)
    assert any(call[0] == "fake-ffmpeg" and "-vn" in call for call in calls)


def test_existing_outputs_require_force_and_force_only_replaces_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    (repo / "cache").mkdir(parents=True)
    video = tmp_path / "source.mkv"
    video.write_bytes(b"video")
    output = repo / "cache" / "fixture"
    output.mkdir(parents=True)
    (output / "opening.wav").write_bytes(b"old")
    _fake_media_tools(monkeypatch, duration=4)
    with pytest.raises(BenchmarkError):
        prepare_benchmark(video, output, clips=[Clip("opening", 0, 1)], repo_root=repo)
    untouched = output / "unrelated.txt"
    untouched.write_text("keep", encoding="utf-8")
    prepare_benchmark(video, output, clips=[Clip("opening", 0, 1)], force=True, repo_root=repo)
    assert (output / "opening.wav").read_bytes() == b"RIFF fixture"
    assert untouched.read_text(encoding="utf-8") == "keep"
