from __future__ import annotations

import json

from scripts.validate_public_artifact import validate
from scripts.validate_release_source import validate as validate_source


def test_release_source_contract_is_valid() -> None:
    assert validate_source() == []


def test_public_artifact_validator_rejects_runtime_config_and_secret(tmp_path) -> None:
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "settings.json").write_text(json.dumps({"api_key": "secret-value"}), encoding="utf-8")

    errors = validate(tmp_path)

    assert any("forbidden runtime configuration" in error for error in errors)
    assert any("non-empty secret field" in error for error in errors)


def test_public_artifact_validator_rejects_nested_legacy_state(tmp_path) -> None:
    backend = tmp_path / "embedded-python" / "backend"
    (backend / "cache").mkdir(parents=True)
    (backend / "logs").mkdir()
    (backend / "config.json").write_text("{}", encoding="utf-8")

    errors = validate(tmp_path)

    assert any("embedded-python/backend/config.json" in error for error in errors)
    assert any("forbidden runtime state: embedded-python/backend/cache" in error for error in errors)
    assert any("forbidden runtime state: embedded-python/backend/logs" in error for error in errors)


def test_public_artifact_validator_accepts_redacted_defaults(tmp_path) -> None:
    (tmp_path / "settings.json").write_text(json.dumps({"api_key": "", "token": "********"}), encoding="utf-8")

    assert validate(tmp_path) == []


def test_public_artifact_validator_rejects_absolute_windows_paths(tmp_path) -> None:
    (tmp_path / "MODELS.txt").write_text(
        "Default model directory: C:\\private\\models",
        encoding="utf-8",
    )

    errors = validate(tmp_path)

    assert errors == ["absolute Windows path: MODELS.txt"]


def test_public_artifact_validator_ignores_standard_library_path_examples(tmp_path) -> None:
    runtime_doc = tmp_path / "embedded-python" / "Lib" / "pathlib.py"
    runtime_doc.parent.mkdir(parents=True)
    runtime_doc.write_text("example = r'C:\\example\\file.txt'", encoding="utf-8")

    assert validate(tmp_path) == []
