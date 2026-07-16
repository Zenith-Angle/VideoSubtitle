from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

import scripts.run_asr_benchmark as runner
from scripts.prepare_asr_benchmark import AUDIO_SPEC, BenchmarkError


def _make_fixture(tmp_path: Path, *, filename: str = "opening.wav", payload: bytes = b"wav fixture") -> tuple[Path, Path]:
    repo = tmp_path / "repo"
    fixture_dir = repo / "cache" / "fixture"
    fixture_dir.mkdir(parents=True)
    wav = fixture_dir / filename
    wav.write_bytes(payload)
    manifest = {
        "schema_version": 1,
        "video": {"sha256": "a" * 64, "bytes": 10, "duration": 2.0},
        "clips": [
            {
                "label": "opening",
                "start": 0.0,
                "end": 1.0,
                "duration": 1.0,
                "file": filename,
                "sha256": hashlib.sha256(payload).hexdigest(),
                "bytes": len(payload),
                "audio": dict(AUDIO_SPEC),
            }
        ],
        "tools": {"ffmpeg": "ffmpeg version test", "ffprobe": "ffprobe version test"},
        "generated_at": "2026-01-01T00:00:00Z",
    }
    (fixture_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return repo, fixture_dir


def test_fixture_hash_and_path_validation(tmp_path: Path) -> None:
    repo, fixture_dir = _make_fixture(tmp_path)
    loaded = runner._validate_fixture(fixture_dir, repo_root=repo)
    assert loaded.clips[0].audio_sha256 == hashlib.sha256(b"wav fixture").hexdigest()
    (fixture_dir / "opening.wav").write_bytes(b"changed")
    with pytest.raises(BenchmarkError):
        runner._validate_fixture(fixture_dir, repo_root=repo)

    repo2, fixture_dir2 = _make_fixture(tmp_path / "path-case", filename="../escape.wav")
    assert repo2 != repo
    with pytest.raises(BenchmarkError):
        runner._validate_fixture(fixture_dir2, repo_root=repo2)


class _FakeAdapter:
    def __init__(self, *, fail: Exception | None = None) -> None:
        self.load_calls = 0
        self.fail = fail

    def load(self) -> None:
        self.load_calls += 1
        if self.fail:
            raise self.fail

    def transcribe(self, _audio_path: Path, _duration: float) -> list[runner.TranscriptSegment]:
        return [runner.TranscriptSegment(0.0, 1.0, "敏感转录", "ja")]


def _patch_runtime(monkeypatch: pytest.MonkeyPatch, adapter: _FakeAdapter) -> None:
    monkeypatch.setattr(runner, "build_adapter", lambda *_args, **_kwargs: adapter)
    monkeypatch.setattr(runner, "_prepare_resource_metrics", lambda: (None, False))
    monkeypatch.setattr(runner, "_git_head", lambda _repo: None)


def test_summary_is_redacted_and_transcript_is_cache_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo, fixture_dir = _make_fixture(tmp_path)
    output = repo / "cache" / "run-private-user-title"
    _patch_runtime(monkeypatch, _FakeAdapter())
    assert runner.run_benchmark(
        fixture_dir,
        output,
        candidate="sensevoice",
        model_path=tmp_path / "private-user" / "model-title",
        model_revision="rev-1",
        repo_root=repo,
    ) == 0
    summary_text = (output / "summary.json").read_text(encoding="utf-8")
    assert "敏感" not in summary_text
    assert "private-user" not in summary_text
    assert "model-title" not in summary_text
    transcripts = json.loads((output / "transcripts.json").read_text(encoding="utf-8"))
    assert transcripts["clips"][0]["segments"][0]["text"] == "敏感转录"
    summary = json.loads(summary_text)
    assert summary["status"] == "ok"
    assert summary["clips"][0]["timestamp_checks"] == {"valid": True, "monotonic": True, "within_clip": True}


def test_failure_writes_redacted_summary_without_error_message(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo, fixture_dir = _make_fixture(tmp_path)
    output = repo / "cache" / "failed"
    _patch_runtime(monkeypatch, _FakeAdapter(fail=RuntimeError("secret path and transcript")))
    assert runner.run_benchmark(
        fixture_dir,
        output,
        candidate="sensevoice",
        model_path=tmp_path / "model",
        model_revision="rev-1",
        repo_root=repo,
    ) == 1
    summary_text = (output / "summary.json").read_text(encoding="utf-8")
    summary = json.loads(summary_text)
    assert summary["status"] == "failed"
    assert summary["error_type"] == "RuntimeError"
    assert "secret" not in summary_text


def test_existing_outputs_need_force_and_force_replaces_exact_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo, fixture_dir = _make_fixture(tmp_path)
    output = repo / "cache" / "run"
    output.mkdir()
    (output / "summary.json").write_text('{"old": true}', encoding="utf-8")
    _patch_runtime(monkeypatch, _FakeAdapter())
    kwargs = {
        "candidate": "sensevoice",
        "model_path": tmp_path / "model",
        "model_revision": "rev-1",
        "repo_root": repo,
    }
    assert runner.run_benchmark(fixture_dir, output, **kwargs) == 1
    assert "old" in (output / "summary.json").read_text(encoding="utf-8")
    untouched = output / "keep.txt"
    untouched.write_text("keep", encoding="utf-8")
    assert runner.run_benchmark(fixture_dir, output, force=True, **kwargs) == 0
    assert "old" not in (output / "summary.json").read_text(encoding="utf-8")
    assert untouched.read_text(encoding="utf-8") == "keep"


def test_qwen_result_maps_to_one_clip_segment() -> None:
    adapter = runner.Qwen3Adapter(Path("model"), "ja")

    class FakeModel:
        def transcribe(self, **kwargs):
            assert kwargs["language"] == "Japanese"
            return [{"text": "hello", "language": "Japanese"}]

    adapter.model = FakeModel()
    segments = adapter.transcribe(Path("opening.wav"), 3.5)
    assert segments == [runner.TranscriptSegment(0.0, 3.5, "hello", "Japanese", True)]


def test_funasr_nano_splits_native_timestamps_without_exceeding_clip() -> None:
    adapter = runner.FunASRNanoAdapter(Path("model"), "ja")

    class FakeModel:
        def generate(self, **kwargs):
            assert kwargs["language"] == "日文"
            return [
                {
                    "text": "こんにちは。次です",
                    "timestamps": [
                        {"token": "こんにちは。", "start_time": 0.1, "end_time": 0.8},
                        {"token": "次", "start_time": 2.0, "end_time": 2.4},
                        {"token": "です", "start_time": 2.4, "end_time": 4.2},
                    ],
                }
            ]

    adapter.model = FakeModel()
    segments = adapter.transcribe(Path("opening.wav"), 3.5)

    assert segments == [
        runner.TranscriptSegment(0.1, 0.8, "こんにちは。", "ja", True),
        runner.TranscriptSegment(2.0, 3.5, "次です", "ja", True),
    ]


def test_funasr_nano_marks_partial_timestamp_text_invalid() -> None:
    adapter = runner.FunASRNanoAdapter(Path("model"), "ja")

    class FakeModel:
        def generate(self, **kwargs):
            return [
                {
                    "text": "完全なテキスト",
                    "timestamps": [
                        {"token": "完全な", "start_time": 0.1, "end_time": 0.8},
                        {"token": "", "start_time": 0.8, "end_time": 1.2},
                    ],
                }
            ]

    adapter.model = FakeModel()

    assert adapter.transcribe(Path("opening.wav"), 2.0) == [
        runner.TranscriptSegment(0.0, 2.0, "完全なテキスト", "ja", False)
    ]


def test_script_can_run_directly_from_repo_root() -> None:
    result = subprocess.run(
        [sys.executable, str(Path(runner.__file__)), "--help"],
        cwd=Path(runner.__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert "--fixture-dir" in result.stdout


def test_resource_probe_keeps_cuda_available_when_peak_reset_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def reset_peak_memory_stats(_device: int) -> None:
            raise RuntimeError("unsupported reset")

    fake_torch = type("FakeTorch", (), {"cuda": FakeCuda})
    monkeypatch.setitem(__import__("sys").modules, "torch", fake_torch)

    module, available = runner._prepare_resource_metrics()

    assert module is fake_torch
    assert available is True
