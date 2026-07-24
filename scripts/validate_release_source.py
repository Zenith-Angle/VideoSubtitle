from __future__ import annotations

import json
import re
import sys
import tomllib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _version_values() -> dict[str, str]:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    package = json.loads((ROOT / "frontend" / "package.json").read_text(encoding="utf-8"))
    tauri = json.loads((ROOT / "frontend" / "src-tauri" / "tauri.conf.json").read_text(encoding="utf-8"))
    cargo = (ROOT / "frontend" / "src-tauri" / "Cargo.toml").read_text(encoding="utf-8")
    cargo_version = re.search(r'^version\s*=\s*"([^"]+)"', cargo, flags=re.MULTILINE)
    if not cargo_version:
        raise ValueError("Cargo package version is missing")
    package_lock = json.loads((ROOT / "frontend" / "package-lock.json").read_text(encoding="utf-8"))
    cargo_lock = (ROOT / "frontend" / "src-tauri" / "Cargo.lock").read_text(encoding="utf-8")
    cargo_lock_version = re.search(
        r'\[\[package\]\]\s+name = "videosubtitle"\s+version = "([^"]+)"',
        cargo_lock,
    )
    python_init = (ROOT / "video_subtitle" / "__init__.py").read_text(encoding="utf-8")
    python_version = re.search(r'^__version__\s*=\s*"([^"]+)"', python_init, flags=re.MULTILINE)
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    readme_version = re.search(r'当前公开版本：`([^`]+)`', readme)
    if not cargo_lock_version or not python_version or not readme_version:
        raise ValueError("Runtime or release-note version is missing")
    return {
        "pyproject": pyproject["project"]["version"],
        "package": package["version"],
        "package_lock": package_lock["version"],
        "tauri": tauri["version"],
        "cargo": cargo_version.group(1),
        "cargo_lock": cargo_lock_version.group(1),
        "python": python_version.group(1),
        "readme": readme_version.group(1),
    }


def validate() -> list[str]:
    errors: list[str] = []
    versions = _version_values()
    if len(set(versions.values())) != 1:
        errors.append(f"Version mismatch: {versions}")

    default_config = json.loads(
        (ROOT / "video_subtitle" / "config" / "default_config.json").read_text(encoding="utf-8")
    )
    serialized = json.dumps(default_config, ensure_ascii=False)
    if any(profile.get("api_key") for profile in default_config.get("llm", {}).get("profiles", {}).values()):
        errors.append("Default configuration contains a non-empty API key")
    if re.search(r'(?i)[a-z]:\\\\', serialized):
        errors.append("Default configuration contains an absolute Windows path")
    if Path(default_config.get("paths", {}).get("model_dir", "")).is_absolute():
        errors.append("Default model_dir must be runtime-relative")

    prepare = (ROOT / "scripts" / "prepare_embedded_python.ps1").read_text(encoding="utf-8")
    if "-LiteralPath (Join-Path $pythonHome \"*\")" in prepare:
        errors.append("Embedded Python copy still uses a non-expanding LiteralPath wildcard")
    for required in (
        'Lib\\site-packages',
        '"Scripts"',
        '"python._pth"',
        "$pythonZipName",
        "$isolatedPaths",
        "$BackendDir",
        "import site",
        "ensurepip --upgrade",
    ):
        if required not in prepare:
            errors.append(f"Embedded Python preparation is missing clean-runtime gate: {required}")
    build = (ROOT / "scripts" / "build_release.ps1").read_text(encoding="utf-8")
    for required in ("npm ci", "--locked", "Model asset validation failed", "Embedded Python preparation failed"):
        if required not in build:
            errors.append(f"Release build is missing required gate: {required}")
    public_build = (ROOT / "scripts" / "build_public_release.ps1").read_text(encoding="utf-8")
    for required in ("$allowList", "$runtimeStatePaths", "$runtimeComplete", "RUNTIME-NOTICE.txt", "validate_public_artifact.py", "artifacts"):
        if required not in public_build:
            errors.append(f"Public package build is missing required gate: {required}")

    model_notice = (ROOT / "release" / "MODELS.txt").read_text(encoding="utf-8")
    model_assets = (ROOT / "video_subtitle" / "infra" / "model_assets.py").read_text(encoding="utf-8")
    if re.search(r"(?i)(?<![A-Za-z0-9_])[A-Z]:\\", model_notice):
        errors.append("Release model notice contains an absolute Windows path")
    if 'DEFAULT_MODEL_DIR = Path("models")' not in model_assets:
        errors.append("Default model directory must be runtime-relative")

    runtime_requirements = (ROOT / "requirements-runtime.txt").read_text(encoding="utf-8").lower()
    for package in ("fastapi", "uvicorn", "pydantic", "httpx", "faster-whisper"):
        if package not in runtime_requirements:
            errors.append(f"Runtime requirements are missing core capability: {package}")
    return errors


def main() -> int:
    errors = validate()
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print("Release source validation passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
