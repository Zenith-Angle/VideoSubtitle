from __future__ import annotations

from types import SimpleNamespace

from fastapi.testclient import TestClient
from video_subtitle.api.routes.config import from_frontend_config, to_frontend_config


def test_health_config_and_models(app) -> None:
    client = TestClient(app)
    health = client.get("/api/health").json()
    assert health["status"] == "online"
    assert health["legacy_status"] == "ok"
    cfg = client.get("/api/config").json()
    assert cfg["asr"]["preset"] == "large-v3-turbo"
    assert cfg["asr"]["engine"] == "faster-whisper"
    models = client.get("/api/models").json()
    assert any(item["key"] == "large-v3-turbo" for item in models)
    assert any(item["key"] == "sensevoice-optimized" for item in models)
    assert any(item["key"] == "whisperx-silero-optimized" for item in models)
    assert not any(item["key"] in {"large-v3", "medium", "small", "base", "tiny"} for item in models)


def test_config_chain_api(app) -> None:
    client = TestClient(app)
    response = client.put("/api/config/llm/chain", json={"chain": ["deepseek_flash", "local_ct2_nllb"]})
    assert response.status_code == 200
    assert client.get("/api/config/llm/chain").json()["chain"] == ["deepseek_flash", "local_ct2_nllb"]


def test_clear_logs_truncates_backend_logs(app, config_manager) -> None:
    log_file = config_manager.paths.logs_dir() / "backend.log"
    log_file.write_text("2026-05-13 10:00:00 [INFO] demo: hello\n", encoding="utf-8")

    client = TestClient(app)
    response = client.delete("/api/logs")

    assert response.status_code == 200
    assert "backend.log" in response.json()["cleared"]
    assert log_file.read_text(encoding="utf-8") == ""


def test_frontend_config_splits_primary_and_fallback_chain() -> None:
    backend_cfg = {
        "llm": {
            "timeout": 60,
            "fallback_chain": ["deepseek_flash", "local_ct2_nllb"],
            "profiles": {
                "deepseek_flash": {
                    "provider": "openai-completions",
                    "api": "openai-completions",
                    "model_id": "deepseek-v4-flash",
                    "thinking": "disabled",
                },
                "local_ct2_nllb": {"provider": "local_ct2", "model_id": "nllb-200-distilled-600m-ct2"},
            },
        },
        "translation": {},
        "asr": {"language": "auto"},
        "paths": {},
    }

    frontend_cfg = to_frontend_config(backend_cfg)

    assert frontend_cfg["translation"]["primary_profile"] == "deepseek_flash"
    assert frontend_cfg["translation"]["fallback_chain"] == ["local_ct2_nllb"]
    assert frontend_cfg["translation"]["enabled"] is True
    assert frontend_cfg["llm_profiles"][0]["provider"] == "openai-completions"
    assert frontend_cfg["llm_profiles"][0]["api"] == "openai-completions"
    assert frontend_cfg["llm_profiles"][0]["thinking"] == "disabled"


def test_frontend_config_merges_primary_and_fallback_chain() -> None:
    frontend_cfg = {
        "translation": {
            "enabled": False,
            "primary_profile": "deepseek_flash",
            "fallback_chain": ["local_ct2_nllb", "deepseek_flash"],
        },
        "llm_profiles": [
            {
                "id": "deepseek_flash",
                "provider": "openai-completions",
                "api": "openai-completions",
                "model": "deepseek-v4-flash",
                "api_key": "",
                "base_url": "https://api.deepseek.com",
                "thinking": "disabled",
                "reasoning_effort": "",
            },
            {
                "id": "local_ct2_nllb",
                "provider": "local_ct2",
                "model": "nllb-200-distilled-600m-ct2",
            },
        ],
    }

    backend_cfg = from_frontend_config(frontend_cfg)

    assert backend_cfg["llm"]["fallback_chain"] == ["deepseek_flash", "local_ct2_nllb"]
    assert backend_cfg["translation"]["enabled"] is False
    assert backend_cfg["llm"]["profiles"]["deepseek_flash"]["api"] == "openai-completions"
    assert backend_cfg["llm"]["profiles"]["deepseek_flash"]["thinking"] == "disabled"


def test_frontend_config_maps_asr_preset_to_compatible_fields() -> None:
    backend_cfg = from_frontend_config({"asr": {"preset": "sensevoice-optimized"}})

    assert backend_cfg["asr"]["preset"] == "sensevoice-optimized"
    assert backend_cfg["asr"]["engine"] == "sensevoice"
    assert backend_cfg["asr"]["model"] == "sensevoice"


def test_create_task_infers_subtitle_kind(app, tmp_path, monkeypatch) -> None:
    created: dict[str, object] = {}

    def fake_create(path, input_type, source_lang=None, glossary=None, **kwargs):
        created["path"] = path
        created["input_type"] = input_type.value

        progress = SimpleNamespace(
            status=SimpleNamespace(value="running"),
            stage=SimpleNamespace(value="post_processing"),
            to_message=lambda: {"overall_progress": 0, "processed_seconds": None, "duration_seconds": None},
        )
        return SimpleNamespace(
            task_id="task-subtitle",
            file_path=path,
            progress=progress,
            result=None,
            error=None,
            input_type=input_type,
        )

    subtitle = tmp_path / "sample_JP.srt"
    subtitle.write_text("1\n00:00:00,000 --> 00:00:01,000\nhello\n", encoding="utf-8")
    import video_subtitle.api.routes.tasks as tasks_route

    monkeypatch.setattr(tasks_route.get_state().tasks, "create", fake_create)
    client = TestClient(app)
    response = client.post("/api/tasks", json={"input_path": str(subtitle), "kind": "video"})

    assert response.status_code == 200
    assert response.json()["input_type"] == "subtitle"
    assert created["input_type"] == "subtitle"


def test_create_task_infers_audio_kind(app, tmp_path, monkeypatch) -> None:
    created: dict[str, object] = {}

    def fake_create(path, input_type, source_lang=None, glossary=None, **kwargs):
        created["path"] = path
        created["input_type"] = input_type.value
        created.update(kwargs)

        progress = SimpleNamespace(
            status=SimpleNamespace(value="running"),
            stage=SimpleNamespace(value="transcribing"),
            to_message=lambda: {"overall_progress": 0, "processed_seconds": None, "duration_seconds": None},
        )
        return SimpleNamespace(
            task_id="task-audio",
            file_path=path,
            progress=progress,
            result=None,
            error=None,
            input_type=input_type,
        )

    audio = tmp_path / "sample.m4s"
    audio.write_bytes(b"demo")
    import video_subtitle.api.routes.tasks as tasks_route

    monkeypatch.setattr(tasks_route.get_state().tasks, "create", fake_create)
    client = TestClient(app)
    response = client.post(
        "/api/tasks",
        json={
            "input_path": str(audio),
            "kind": "video",
            "asr_preset": "large-v3-turbo",
        },
    )

    assert response.status_code == 200
    assert response.json()["input_type"] == "audio"
    assert created["input_type"] == "audio"
    assert created["asr_preset"] == "large-v3-turbo"


def test_create_task_infers_batch_for_directory(app, tmp_path, monkeypatch) -> None:
    created: dict[str, object] = {}

    def fake_batch_create(path):
        created["path"] = path

        return SimpleNamespace(
            batch_id="batch-1",
            directory=path,
            status=SimpleNamespace(value="running"),
            total=0,
            completed=0,
            error=None,
        )

    import video_subtitle.api.routes.tasks as tasks_route

    monkeypatch.setattr(tasks_route.get_state().batches, "create", fake_batch_create)
    client = TestClient(app)
    response = client.post("/api/tasks", json={"input_path": str(tmp_path), "kind": "video"})

    assert response.status_code == 200
    assert response.json()["input_type"] == "batch"
    assert created["path"] == tmp_path


def test_create_task_passes_asr_preset_to_registry(app, tmp_path, monkeypatch) -> None:
    created: dict[str, object] = {}

    def fake_create(path, input_type, source_lang=None, glossary=None, **kwargs):
        created.update(kwargs)

        progress = SimpleNamespace(
            status=SimpleNamespace(value="running"),
            stage=SimpleNamespace(value="transcribing"),
            to_message=lambda: {"overall_progress": 0, "processed_seconds": 12.0, "duration_seconds": 60.0},
        )
        return SimpleNamespace(
            task_id="task-video",
            file_path=path,
            progress=progress,
            result=None,
            error=None,
            input_type=input_type,
        )

    video = tmp_path / "sample.mkv"
    video.write_bytes(b"demo")
    import video_subtitle.api.routes.tasks as tasks_route

    monkeypatch.setattr(tasks_route.get_state().tasks, "create", fake_create)
    client = TestClient(app)
    response = client.post(
        "/api/tasks",
        json={
            "input_path": str(video),
            "kind": "video",
            "asr_preset": "whisperx-silero-optimized",
            "asr_engine": "whisperx",
            "asr_model": "large-v3-turbo",
        },
    )

    assert response.status_code == 200
    assert response.json()["progress"]["processed_seconds"] == 12.0
    assert created["asr_preset"] == "whisperx-silero-optimized"
    assert created["asr_engine"] == "whisperx"
