from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.prepare_asr_benchmark import AUDIO_SPEC, BenchmarkError
from scripts.prepare_translation_benchmark import (
    Cue,
    FixtureWindow,
    _cue_hash,
    parse_srt_text,
    prepare_translation_benchmark,
    validate_audio_fixture,
    validate_output_dir,
)


def _write_audio_fixture(repo: Path, windows: list[tuple[str, float, float]]) -> Path:
    fixture = repo / "cache" / "audio-fixture"
    fixture.mkdir(parents=True, exist_ok=True)
    clips = []
    for label, start, end in windows:
        filename = f"{label}.wav"
        data = f"wav:{label}".encode("ascii")
        (fixture / filename).write_bytes(data)
        clips.append(
            {
                "label": label,
                "start": start,
                "end": end,
                "duration": end - start,
                "file": filename,
                "sha256": hashlib.sha256(data).hexdigest(),
                "bytes": len(data),
                "audio": dict(AUDIO_SPEC),
            }
        )
    manifest = {
        "schema_version": 1,
        "video": {"sha256": "a" * 64, "bytes": 1, "duration": 10.0},
        "clips": clips,
        "tools": {"ffmpeg": "ffmpeg test", "ffprobe": "ffprobe test"},
        "generated_at": "2026-07-17T00:00:00Z",
    }
    (fixture / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return fixture


def _write_source(path: Path, *, suffix: str = "") -> bytes:
    content = (
        "1\n00:00:00,000 --> 00:00:01,000\n第一句\n\n"
        f"2\n00:00:01,500 --> 00:00:02,500\n第二句{suffix}\n\n"
        "3\n00:00:03,000 --> 00:00:04,000\n第三句\n\n"
        "4\n00:00:05,000 --> 00:00:07,000\n第四句\n"
    ).encode("utf-8")
    path.write_bytes(content)
    return content


def test_selection_preserves_timestamps_renumbers_and_hashes(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "cache").mkdir(parents=True)
    source = tmp_path / "private title 日本.srt"
    source_bytes = _write_source(source)
    fixture = _write_audio_fixture(repo, [("opening", 0, 2), ("late", 4, 6)])
    output = repo / "cache" / "translation-fixture"

    manifest = prepare_translation_benchmark(source, fixture, output, repo_root=repo)

    assert (output / "source.srt").read_text(encoding="utf-8") == (
        "1\n00:00:00,000 --> 00:00:01,000\n第一句\n\n"
        "2\n00:00:01,500 --> 00:00:02,500\n第二句\n\n"
        "3\n00:00:05,000 --> 00:00:07,000\n第四句\n\n"
    )
    assert manifest["source"] == {"sha256": hashlib.sha256(source_bytes).hexdigest(), "bytes": len(source_bytes)}
    assert [item["selected_cue_count"] for item in manifest["windows"]] == [2, 1]
    assert manifest["combined"]["cue_count"] == 3
    assert manifest["combined"]["cue_sha256"] == _cue_hash(parse_srt_text((output / "source.srt").read_text(encoding="utf-8")))
    serialized = json.dumps(manifest, ensure_ascii=False)
    assert "private title" not in serialized
    assert "第一句" not in serialized
    assert "media title" not in serialized
    assert json.loads((output / "manifest.json").read_text(encoding="utf-8")) == manifest


def test_strict_srt_validation_rejects_malformed_or_unparsed_blocks() -> None:
    valid = "1\n00:00:00,000 --> 00:00:01,000\n日本語\n"
    assert parse_srt_text(valid)[0].text == "日本語"
    malformed = [
        "1\n00:00:00,000 --> 00:00:01,000\n日本語\n\n2\nnot timing\ntext",
        "1\n00:00:00,000 --> 00:00:01,000\n日本語\n2\n00:00:02,000 --> 00:00:03,000\n次",
        "1\n00:00:00,000 --> 00:00:01,000\n日本語\n\n1\n00:00:02,000 --> 00:00:03,000\n重複",
        "1\n00:00:61,000 --> 00:01:01,000\n不合法",
        "1\n00:00:00,000 --> 00:00:01,000\n   ",
    ]
    for content in malformed:
        with pytest.raises(BenchmarkError):
            parse_srt_text(content)


def test_containment_and_audio_manifest_interval_validation(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "cache").mkdir(parents=True)
    with pytest.raises(BenchmarkError):
        validate_output_dir(repo / "cache", repo_root=repo)
    with pytest.raises(BenchmarkError):
        validate_output_dir(tmp_path / "outside", repo_root=repo)
    fixture = _write_audio_fixture(repo, [("a", 0, 2), ("b", 1, 3)])
    with pytest.raises(BenchmarkError, match="must not overlap"):
        validate_audio_fixture(fixture, repo_root=repo)
    with pytest.raises(BenchmarkError):
        validate_audio_fixture(tmp_path / "outside-fixture", repo_root=repo)


def test_existing_targets_require_force_and_force_preserves_unrelated_files(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "cache").mkdir(parents=True)
    source = tmp_path / "source.srt"
    _write_source(source)
    fixture = _write_audio_fixture(repo, [("window", 0, 2)])
    output = repo / "cache" / "translation-fixture"
    prepare_translation_benchmark(source, fixture, output, repo_root=repo)
    unrelated = output / "unrelated.txt"
    unrelated.write_text("keep", encoding="utf-8")
    with pytest.raises(BenchmarkError):
        prepare_translation_benchmark(source, fixture, output, repo_root=repo)
    _write_source(source, suffix=" updated")
    manifest = prepare_translation_benchmark(source, fixture, output, force=True, repo_root=repo)
    assert unrelated.read_text(encoding="utf-8") == "keep"
    assert "updated" in (output / "source.srt").read_text(encoding="utf-8")
    assert json.loads((output / "manifest.json").read_text(encoding="utf-8")) == manifest


def test_direct_help() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/prepare_translation_benchmark.py", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "--source-srt" in result.stdout
    assert "--audio-fixture-dir" in result.stdout
    assert "--output-dir" in result.stdout
