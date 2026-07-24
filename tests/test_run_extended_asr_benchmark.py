from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import scripts.run_extended_asr_benchmark as runner
from scripts.prepare_asr_benchmark import AUDIO_SPEC, BenchmarkError


def _make_fixture(tmp_path: Path, *, clips: int = 2) -> tuple[Path, Path]:
    repo = tmp_path / "repo"
    fixture = repo / "cache" / "fixture"
    fixture.mkdir(parents=True)
    entries = []
    for index in range(clips):
        label = f"clip-{index}"
        payload = f"wav-{index}".encode()
        wav = fixture / f"{label}.wav"
        wav.write_bytes(payload)
        entries.append(
            {
                "label": label,
                "start": float(index),
                "end": float(index + 1),
                "duration": 1.0,
                "file": wav.name,
                "sha256": hashlib.sha256(payload).hexdigest(),
                "bytes": len(payload),
                "audio": dict(AUDIO_SPEC),
            }
        )
    manifest = {
        "schema_version": 1,
        "video": {"sha256": "a" * 64, "bytes": 1, "duration": float(clips + 1)},
        "clips": entries,
        "tools": {"ffmpeg": "test", "ffprobe": "test"},
        "generated_at": "2026-01-01T00:00:00Z",
    }
    (fixture / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return repo, fixture


class FakeAdapter:
    def __init__(self, *, fail: Exception | None = None) -> None:
        self.load_calls = 0
        self.transcribe_calls = 0
        self.fail = fail

    def load(self) -> None:
        self.load_calls += 1
        if self.fail:
            raise self.fail

    def transcribe(self, _path: Path, duration: float) -> list[runner.TranscriptSegment]:
        self.transcribe_calls += 1
        if self.fail:
            raise self.fail
        return [runner.TranscriptSegment(0.0, duration, "aaaaaaaaaaaaaaaa", "ja", "ctc_window")]


def _run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, adapter: FakeAdapter, **kwargs: object) -> tuple[Path, Path]:
    repo, fixture = _make_fixture(tmp_path)
    model = repo / "models" / "fake"
    model.mkdir(parents=True)
    output = repo / "cache" / "run"
    monkeypatch.setattr(runner, "_resource_snapshot", lambda _device: {"rss_bytes": None, "nvidia": None, "device": "cpu"})
    monkeypatch.setattr(runner, "_dependency_versions", lambda: {"fake": "1"})
    result = runner.run_benchmark(
        fixture,
        output,
        profile="transformers-ctc",
        model_path=model,
        model_revision="fake-rev",
        repo_root=repo,
        adapter_factory=lambda *_args, **_kwargs: adapter,
        **kwargs,
    )
    assert result == 0
    return repo, output


def test_fixture_hash_and_directory_escape_are_rejected(tmp_path: Path) -> None:
    repo, fixture = _make_fixture(tmp_path)
    loaded = runner._validate_fixture(fixture, repo_root=repo)
    assert loaded.manifest_sha256 == hashlib.sha256((fixture / "manifest.json").read_bytes()).hexdigest()
    with pytest.raises(BenchmarkError):
        runner._validate_model_path(tmp_path / "outside-model", repo_root=repo)
    (fixture / "clip-0.wav").write_bytes(b"changed")
    with pytest.raises(BenchmarkError):
        runner._validate_fixture(fixture, repo_root=repo)


def test_warmups_are_excluded_and_model_loads_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = FakeAdapter()
    _repo, output = _run(tmp_path, monkeypatch, adapter, warmup_runs=2, timed_runs=2)
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert adapter.load_calls == 1
    assert adapter.transcribe_calls == 8
    assert summary["timing"]["warmup_runs"] == 2
    assert summary["timing"]["timed_runs"] == 2
    assert len([item for item in summary["timing"]["rounds"] if item["kind"] == "timed"]) == 2
    assert summary["clips"][0]["timestamp_origin"] == "ctc_window"


def test_duplicate_run_is_rejected_without_force(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = FakeAdapter()
    repo, output = _run(tmp_path, monkeypatch, adapter)
    before = (output / "summary.json").read_text(encoding="utf-8")
    fixture = repo / "cache" / "fixture"
    result = runner.run_benchmark(
        fixture,
        output,
        profile="transformers-ctc",
        model_path=repo / "models" / "fake",
        model_revision="fake-rev",
        repo_root=repo,
        adapter_factory=lambda *_args, **_kwargs: FakeAdapter(),
    )
    assert result == 1
    assert (output / "summary.json").read_text(encoding="utf-8") == before


def test_failed_run_only_writes_error_type(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = FakeAdapter(fail=RuntimeError("private media path /secret/transcript"))
    repo, fixture = _make_fixture(tmp_path)
    model = repo / "models" / "fake"
    model.mkdir(parents=True)
    output = repo / "cache" / "failed"
    monkeypatch.setattr(runner, "_dependency_versions", lambda: {})
    assert runner.run_benchmark(fixture, output, profile="faster-whisper", model_path=model, model_revision="r", repo_root=repo, adapter_factory=lambda *_a, **_k: adapter) == 1
    summary_text = (output / "summary.json").read_text(encoding="utf-8")
    summary = json.loads(summary_text)
    assert summary["status"] == "failed"
    assert summary["error_type"] == "RuntimeError"
    assert "private media" not in summary_text
    assert "/secret" not in summary_text


def test_structure_risk_metrics_capture_repetition() -> None:
    segments = [
        runner.TranscriptSegment(0, 1, "abcdefghabcdefgh", "ja", "model_native"),
        runner.TranscriptSegment(1, 2, "abcdefghabcdefgh", "ja", "model_native"),
    ]
    risks = runner._structure_risks(segments)
    assert risks["duplicate_8gram_ratio"] > 0
    assert risks["max_same_character_run"] == 1
    assert risks["adjacent_substantive_repeat"] is True
    assert risks["empty_output"] is False


def test_sherpa_factories_match_installed_public_api(tmp_path: Path) -> None:
    calls: list[tuple[str, dict[str, object]]] = []

    class FakeRecognizer:
        @staticmethod
        def from_nemo_ctc(**kwargs: object) -> str:
            calls.append(("ctc", kwargs))
            return "ctc-recognizer"

        @staticmethod
        def from_transducer(**kwargs: object) -> str:
            calls.append(("transducer", kwargs))
            return "transducer-recognizer"

        @staticmethod
        def from_qwen3_asr(**kwargs: object) -> str:
            calls.append(("qwen3", kwargs))
            return "qwen3-recognizer"

    module = type("FakeSherpa", (), {"OfflineRecognizer": FakeRecognizer})
    model = tmp_path / "model.onnx"
    tokens = tmp_path / "tokens.txt"
    encoder = tmp_path / "encoder.onnx"
    decoder = tmp_path / "decoder.onnx"
    joiner = tmp_path / "joiner.onnx"
    conv_frontend = tmp_path / "conv_frontend.onnx"
    tokenizer = tmp_path / "tokenizer"

    assert runner._build_sherpa_recognizer(module, "sherpa-onnx-ctc", model, tokens, None, None, None, "cpu") == "ctc-recognizer"
    assert runner._build_sherpa_recognizer(module, "sherpa-onnx-transducer", model, tokens, encoder, decoder, joiner, "cpu") == "transducer-recognizer"
    assert runner._build_sherpa_recognizer(module, "sherpa-onnx-qwen3", model, None, encoder, decoder, None, "cpu", conv_frontend, tokenizer) == "qwen3-recognizer"
    assert calls[0][1]["model"] == str(model)
    assert calls[1][1]["encoder"] == str(encoder)
    assert calls[2][1]["feature_dim"] == 128
    assert calls[2][1]["tokenizer"] == str(tokenizer)


def test_cli_rejects_missing_sherpa_components() -> None:
    with pytest.raises(SystemExit):
        runner.main(
            [
                "--fixture-dir",
                "cache/fixture",
                "--output-dir",
                "cache/out",
                "--profile",
                "sherpa-onnx-transducer",
                "--model-path",
                "models/m",
                "--model-revision",
                "r",
                "--tokens",
                "models/tokens.txt",
            ]
        )

    with pytest.raises(SystemExit):
        runner.main(
            [
                "--fixture-dir",
                "cache/fixture",
                "--output-dir",
                "cache/out",
                "--profile",
                "sherpa-onnx-qwen3",
                "--model-path",
                "models/qwen3",
                "--model-revision",
                "r",
            ]
        )
