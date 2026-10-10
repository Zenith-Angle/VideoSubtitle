from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from video_subtitle.api.routes.config import from_frontend_config, to_frontend_config


def authenticated_client(app) -> TestClient:
    return TestClient(
        app,
        headers={"X-VideoSubtitle-Token": app.state.session_security.token},
    )


def test_task_list_orders_single_and_batch_records_by_creation(app, monkeypatch, tmp_path):
    from video_subtitle.api.routes import tasks as route
    from video_subtitle.domain.enums import InputType
    from video_subtitle.services.task_service import ManagedTask
    from video_subtitle.services.batch_service import BatchTask

    older = ManagedTask('older', tmp_path / 'old.srt', InputType.SUBTITLE, created_at=10)
    newer = ManagedTask('newer', tmp_path / 'new.srt', InputType.SUBTITLE, created_at=30)
    batch = BatchTask('batch', tmp_path, created_at=20)
    monkeypatch.setattr(route.get_state().tasks, 'list', lambda: [older, newer])
    monkeypatch.setattr(route.get_state().batches, 'list', lambda: [batch])
    response = authenticated_client(app).get('/api/tasks')
    assert response.status_code == 200
    assert [task['id'] for task in response.json()] == ['newer', 'batch', 'older']


def test_manual_edit_marks_output_pending_in_task_detail(app, tmp_path):
    from video_subtitle.api.routes import tasks as route
    from video_subtitle.domain.enums import InputType, TaskStatus, TaskStage

    source = tmp_path / 'edit.srt'
    source.write_text('1\n00:00:00,000 --> 00:00:02,000\n原文\n', encoding='utf8')
    task = route.get_state().tasks.create(source, InputType.SUBTITLE, _start=False)
    task._set_status(TaskStatus.FINISHED, TaskStage.FINISHED)
    task.progress.detail = '任务完成'
    state_path = tmp_path / 'run' / 'direct-translation-cache' / 'key' / 'state.json'
    state_path.parent.mkdir(parents=True)
    state_path.write_text(json.dumps({'schema': 'direct-translation-v1', 'events': [],
        'entries': [{'source': {'id': 1}, 'text': '旧译文', 'state': 'ready', 'issue': ''}],
        'summary': {'schema': 'direct-translation-v1', 'total': 1, 'ready': 1}}), encoding='utf8')
    task.agent = {'state_path': str(state_path)}

    client = authenticated_client(app)
    response = client.post(f'/api/tasks/{task.task_id}/agent/cues', json={'cue_id': 1, 'text': '新译文'})
    assert response.status_code == 200
    record = client.get(f'/api/tasks/{task.task_id}').json()
    assert record['status'] == 'needs_attention'
    assert record['stage_detail'] == '译文修改已保存，等待重新发布'
    assert json.loads(state_path.read_text(encoding='utf8'))['entries'][0]['text'] == '新译文'


def test_health_config_and_models(app) -> None:
    client = authenticated_client(app)
    health = client.get("/api/health").json()
    assert health["status"] == "online"
    assert health["legacy_status"] == "ok"
    from video_subtitle import __version__
    assert health["version"] == __version__
    cfg = client.get("/api/config").json()
    assert cfg["asr"]["preset"] == "large-v3"
    assert cfg["asr"]["engine"] == "faster-whisper"
    assert cfg["workflow"]["mode"] == "direct"
    models = client.get("/api/models").json()
    assert any(item["key"] == "large-v3-turbo" for item in models)
    assert any(item["key"] == "sensevoice-optimized" for item in models)
    assert any(item["key"] == "whisperx-silero-optimized" for item in models)
    assert not any(item["key"] in {"medium", "small", "base", "tiny"} for item in models)


def test_local_path_browser_lists_backend_files(app, tmp_path) -> None:
    media_dir = tmp_path / "media"
    media_dir.mkdir()
    movie = media_dir / "movie.mp4"
    movie.write_bytes(b"video")
    (media_dir / "season").mkdir()
    client = authenticated_client(app)

    response = client.post(
        "/api/local-paths/browse",
        json={"path": str(media_dir)},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["current_path"] == str(media_dir.resolve())
    assert payload["parent_path"] == str(tmp_path.resolve())
    assert [(item["name"], item["is_dir"]) for item in payload["entries"]] == [
        ("season", True),
        ("movie.mp4", False),
    ]
    assert payload["entries"][1]["path"] == str(movie.resolve())


def test_local_path_browser_uses_parent_for_file_initial_path(app, tmp_path) -> None:
    movie = tmp_path / "movie.mp4"
    movie.write_bytes(b"video")
    client = authenticated_client(app)

    response = client.post("/api/local-paths/browse", json={"path": str(movie)})

    assert response.status_code == 200
    assert response.json()["current_path"] == str(tmp_path.resolve())


def test_local_path_browser_rejects_relative_paths(app) -> None:
    client = authenticated_client(app)

    response = client.post("/api/local-paths/browse", json={"path": "relative/media"})

    assert response.status_code == 400
    assert response.json()["detail"] == "本机路径必须是绝对路径"


def test_local_path_browser_bounds_large_directory_listing(app, tmp_path) -> None:
    media_dir = tmp_path / "many"
    media_dir.mkdir()
    for index in range(501):
        (media_dir / f"clip-{index:03d}.mp4").touch()
    client = authenticated_client(app)

    response = client.post("/api/local-paths/browse", json={"path": str(media_dir)})

    assert response.status_code == 200
    payload = response.json()
    assert payload["truncated"] is True
    assert len(payload["entries"]) == 500


def test_browser_upload_preserves_safe_original_filename(app) -> None:
    import video_subtitle.api.routes.tasks as tasks_route

    client = authenticated_client(app)
    response = client.post(
        "/api/uploads",
        content=b"1\n00:00:00,000 --> 00:00:01,000\nhello\n",
        headers={"X-VideoSubtitle-Filename": "demo%20movie_JP.srt"},
    )

    assert response.status_code == 200
    record = response.json()
    resolved = tasks_route.get_state().uploads.resolve(record["upload_id"])
    assert resolved is not None
    payload, metadata = resolved
    assert payload.name == "demo movie_JP.srt"
    assert payload.parent.name == "source"
    assert metadata["original_name"] == "demo movie_JP.srt"


def test_uploaded_task_has_single_owner_and_downloadable_artifacts(app, monkeypatch) -> None:
    from video_subtitle.domain.models import TaskResult
    from video_subtitle.services.task_service import TaskService
    import video_subtitle.api.routes.tasks as tasks_route

    def fake_run_subtitle(self, subtitle_path, source_lang, glossary, callbacks):
        assert subtitle_path.name == "scene_JP.srt"
        assert self.output_dir is not None
        self.output_dir.mkdir(parents=True, exist_ok=True)
        original = self.output_dir / "scene_jp.srt"
        translated = self.output_dir / "scene.srt"
        original.write_text("original", encoding="utf-8")
        translated.write_text("translated", encoding="utf-8")
        return TaskResult(original, translated, "ja", 1, 0.01)

    monkeypatch.setattr(TaskService, "run_subtitle", fake_run_subtitle)
    client = authenticated_client(app)
    upload = client.post(
        "/api/uploads",
        content=b"subtitle",
        headers={"X-VideoSubtitle-Filename": "scene_JP.srt"},
    ).json()

    created = client.post("/api/tasks", json={"upload_id": upload["upload_id"], "kind": "subtitle"})
    assert created.status_code == 200
    task_id = created.json()["id"]
    task = tasks_route.get_state().tasks.get(task_id)
    assert task is not None and task.thread is not None
    task.thread.join(timeout=2)

    metadata = tasks_route.get_state().uploads.metadata(upload["upload_id"])
    assert metadata is not None
    assert metadata["status"] == "finished"
    assert metadata["task_id"] == task_id
    snapshot = client.get(f"/api/tasks/{task_id}").json()
    assert {item["kind"] for item in snapshot["artifacts"]} == {"original", "translated"}
    downloaded = client.get(f"/api/tasks/{task_id}/artifacts/translated", headers={'Origin': 'http://tauri.localhost'})
    assert downloaded.status_code == 200
    assert downloaded.content == b"translated"
    assert 'Content-Disposition' in downloaded.headers['access-control-expose-headers']
    assert client.post("/api/tasks", json={"upload_id": upload["upload_id"], "kind": "subtitle"}).status_code == 404


def test_config_chain_api(app, config_manager) -> None:
    config_manager.upsert_profile('local_ct2_nllb', {'provider': 'local_ct2', 'model_id': 'legacy-model'})
    client = authenticated_client(app)
    response = client.put("/api/config/llm/chain", json={"chain": ["deepseek_flash", "local_ct2_nllb"]})
    assert response.status_code == 400
    assert "不支持" in response.json()["detail"]
    assert client.get("/api/config/llm/chain").json()["chain"] == ["deepseek_flash"]


@pytest.mark.parametrize(
    "primary,fallback",
    [
        ("missing", []),
        ("deepseek_flash", ["deepseek_flash"]),
        ("local_ct2_nllb", []),
    ],
)
def test_full_config_update_rejects_invalid_completion_chain(app, primary, fallback) -> None:
    client = authenticated_client(app)

    response = client.put(
        "/api/config",
        json={"translation": {"primary_profile": primary, "fallback_chain": fallback}},
    )

    assert response.status_code == 400


def test_profile_connection_check_does_not_claim_network_success(app) -> None:
    client = authenticated_client(app)

    response = client.post("/api/config/llm/profiles/deepseek_flash/test")

    assert response.status_code == 200
    assert response.json()["ok"] is False
    assert response.json()["validation"] == "format_only"
    assert response.json()["request_sent"] is False
    assert response.json()["cost_risk"] is True


def test_profile_connection_check_runs_one_real_probe_after_cost_ack(app, config_manager, monkeypatch) -> None:
    import video_subtitle.api.routes.config as config_route

    captured = {}

    class FakeTransport:
        def __init__(self, config):
            captured["config"] = config

        def probe_chat_completion(self):
            captured["calls"] = captured.get("calls", 0) + 1
            return {"choices": [{"message": {"content": "OK"}}]}

    monkeypatch.setenv("TEST_REMOTE_API_KEY", "environment-secret")
    monkeypatch.setattr(config_route, "RemoteTransport", FakeTransport)
    config_manager.upsert_profile(
        "remote",
        {
            "provider": "openai-completions",
            "model_id": "model-1",
            "base_url": "https://gateway.example.test/vendor/v1",
            "api_key": "stored-secret",
            "api_key_env": "TEST_REMOTE_API_KEY",
            "auth_mode": "bearer",
            "request_retries": 5,
        },
    )

    response = authenticated_client(app).post(
        "/api/config/llm/profiles/remote/test",
        json={"acknowledge_cost": True},
    )

    assert response.status_code == 200
    assert response.json()["ok"] is True
    assert response.json()["request_sent"] is True
    assert captured["calls"] == 1
    assert captured["config"].api_key == "environment-secret"
    assert captured["config"].request_retries == 0


def test_config_api_rejects_unsafe_remote_url_without_persisting(app, config_manager) -> None:
    client = authenticated_client(app)
    before = config_manager.get()
    payload = client.get("/api/config").json()
    payload["llm_profiles"].append(
        {
            "id": "unsafe",
            "name": "unsafe",
            "provider": "openai-completions",
            "model": "model",
            "base_url": "http://api.example.test/v1",
            "auth_mode": "none",
            "enabled": False,
        }
    )

    response = client.put("/api/config", json=payload)

    assert response.status_code == 400
    assert "HTTPS" in response.json()["detail"]
    assert config_manager.get() == before


def test_profile_api_key_patch_has_preserve_clear_and_replace_states() -> None:
    existing = {
        "llm": {
            "profiles": {
                "remote": {
                    "provider": "openai-completions",
                    "model_id": "model",
                    "base_url": "https://example.invalid/v1",
                    "api_key": "old-secret",
                }
            }
        }
    }

    def converted(api_key_marker=...):
        profile = {
            "id": "remote",
            "provider": "openai-completions",
            "model": "model",
            "base_url": "https://example.invalid/v1",
        }
        if api_key_marker is not ...:
            profile["api_key"] = api_key_marker
        return from_frontend_config({"llm_profiles": [profile]}, existing)["llm"]["profiles"]["remote"]

    assert converted()["api_key"] == "old-secret"
    assert converted("********")["api_key"] == "old-secret"
    assert converted(None)["api_key"] == ""
    assert converted("")["api_key"] == ""
    assert converted("new-secret")["api_key"] == "new-secret"


def test_profile_display_name_round_trips_separately_from_stable_id() -> None:
    backend = from_frontend_config(
        {
            "llm_profiles": [
                {
                    "id": "stable-id",
                    "name": "Local Gateway",
                    "provider": "openai-completions",
                    "model": "model",
                    "base_url": "https://gateway.example.test/v1",
                    "auth_mode": "none",
                }
            ],
            "translation": {"primary_profile": "stable-id", "fallback_chain": []},
        }
    )

    frontend = to_frontend_config(backend)

    assert backend["llm"]["profiles"]["stable-id"]["display_name"] == "Local Gateway"
    assert frontend["llm_profiles"][0]["id"] == "stable-id"
    assert frontend["llm_profiles"][0]["name"] == "Local Gateway"


def test_clear_logs_truncates_backend_logs(app, config_manager) -> None:
    log_file = config_manager.paths.logs_dir() / "backend.log"
    log_file.write_text("2026-05-13 10:00:00 [INFO] demo: hello\n", encoding="utf-8")

    client = authenticated_client(app)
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
                    "prompt_format": "numbered",
                    "temperature": 0.2,
                    "top_p": 0.8,
                    "think": False,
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
    assert frontend_cfg["llm_profiles"][0]["prompt_format"] == "numbered"
    assert frontend_cfg["llm_profiles"][0]["temperature"] == 0.2
    assert frontend_cfg["llm_profiles"][0]["top_p"] == 0.8
    assert frontend_cfg["llm_profiles"][0]["think"] is False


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
                "max_cues_per_request": 50,
                "max_request_chars": 48_000,
                "max_output_tokens": 8_192,
                "reasoning_effort": "",
                "prompt_format": "numbered",
                "temperature": 0.2,
                "top_p": 0.8,
                "think": False,
            },
            {
                "id": "local_ct2_nllb",
                "provider": "local_ct2",
                "model": "nllb-200-distilled-600m-ct2",
            },
        ],
    }

    backend_cfg = from_frontend_config(frontend_cfg)

    assert backend_cfg["llm"]["fallback_chain"] == [
        "deepseek_flash",
        "local_ct2_nllb",
        "deepseek_flash",
    ]
    assert backend_cfg["translation"]["enabled"] is False
    assert backend_cfg["llm"]["profiles"]["deepseek_flash"]["api"] == "openai-completions"
    assert backend_cfg["llm"]["profiles"]["deepseek_flash"]["thinking"] == "disabled"
    assert backend_cfg["llm"]["profiles"]["deepseek_flash"]["max_cues_per_request"] == 50
    assert backend_cfg["llm"]["profiles"]["deepseek_flash"]["max_request_chars"] == 48_000
    assert backend_cfg["llm"]["profiles"]["deepseek_flash"]["max_output_tokens"] == 8_192
    assert backend_cfg["llm"]["profiles"]["deepseek_flash"]["prompt_format"] == "numbered"
    assert backend_cfg["llm"]["profiles"]["deepseek_flash"]["temperature"] == 0.2
    assert backend_cfg["llm"]["profiles"]["deepseek_flash"]["top_p"] == 0.8
    assert backend_cfg["llm"]["profiles"]["deepseek_flash"]["think"] is False


def test_remote_long_document_limits_survive_complete_frontend_round_trip() -> None:
    backend_cfg = {
        "llm": {
            "timeout": 60,
            "fallback_chain": ["remote"],
            "profiles": {
                "remote": {
                    "display_name": "Remote",
                    "provider": "openai-completions",
                    "api": "openai-completions",
                    "model_id": "model-id",
                    "base_url": "https://api.example.test/v1",
                    "auth_mode": "none",
                    "max_cues_per_request": 50,
                    "max_request_chars": 48_000,
                    "max_output_tokens": 8_192,
                }
            },
        },
        "translation": {},
        "asr": {},
        "paths": {},
    }

    frontend_cfg = to_frontend_config(backend_cfg)
    restored = from_frontend_config(frontend_cfg, backend_cfg)
    profile = restored["llm"]["profiles"]["remote"]

    assert profile["max_cues_per_request"] == 50
    assert profile["max_request_chars"] == 48_000
    assert profile["max_output_tokens"] == 8_192


def test_public_config_never_exposes_credentials_embedded_in_url() -> None:
    cfg = {
        "llm": {
            "timeout": 60,
            "fallback_chain": ["remote"],
            "profiles": {
                "remote": {
                    "provider": "openai-completions",
                    "model_id": "model",
                    "base_url": "https://user:secret@example.test/v1",
                    "api_key": "another-secret",
                }
            },
        },
        "translation": {},
        "asr": {},
        "paths": {},
    }

    public = to_frontend_config(cfg)
    serialized = json.dumps(public)

    assert public["llm_profiles"][0]["base_url"] == ""
    assert public["llm"]["profiles"]["remote"]["base_url"] == ""
    assert "secret" not in serialized


def test_frontend_config_preserves_subtitle_planning_options() -> None:
    frontend_cfg = {
        "translation": {
            "primary_profile": "deepseek_flash",
            "fallback_chain": [],
            "subtitle_planning": {
                "enabled": True,
                "preprocess_enabled": True,
                "postprocess_enabled": True,
                "predictive_completion": False,
                "predictive_threshold": 0.99,
            },
        }
    }

    backend_cfg = from_frontend_config(frontend_cfg)

    assert backend_cfg["translation"]["subtitle_planning"]["predictive_completion"] is False
    assert backend_cfg["translation"]["subtitle_planning"]["predictive_threshold"] == 0.99


def test_frontend_config_maps_asr_preset_to_compatible_fields() -> None:
    backend_cfg = from_frontend_config({"asr": {"preset": "sensevoice-optimized"}})

    assert backend_cfg["asr"]["preset"] == "sensevoice-optimized"
    assert backend_cfg["asr"]["engine"] == "sensevoice"
    assert backend_cfg["asr"]["model"] == "sensevoice"


def test_frontend_source_language_is_persisted_to_asr() -> None:
    backend_cfg = from_frontend_config(
        {"translation": {"source_language": "ja", "primary_profile": "deepseek_flash", "fallback_chain": []}}
    )

    assert backend_cfg["asr"]["language"] == "ja"


def test_translation_services_api_keeps_credentials_private_and_model_name_compatible(app, config_manager) -> None:
    client = authenticated_client(app)
    response = client.put(
        "/api/config/llm/services/gateway",
        json={
            "profile": {
                "display_name": "My Gateway",
                "provider": "openai-completions",
                "model_id": "provider-model-id",
                "model_name": "Readable Model",
                "base_url": "https://gateway.example.test/v1",
                "auth_mode": "bearer",
                "request_retries": 4,
                "timeout": 91,
                "max_cues_per_request": 60,
                "max_request_chars": 64000,
                "max_output_tokens": 12288,
                "system_prompt": "Translate faithfully.",
            },
            "credential_action": "replace",
            "api_key": "new-secret-value",
            "make_primary": True,
        },
    )

    assert response.status_code == 200
    state = response.json()
    assert state["primary_service"] == "gateway"
    service = next(item for item in state["services"] if item["id"] == "gateway")
    assert service["service_name"] == "My Gateway"
    assert service["model_id"] == "provider-model-id"
    assert service["model_name"] == "Readable Model"
    assert service["request_retries"] == 4
    assert service["timeout"] == 91
    assert service["max_cues_per_request"] == 60
    assert service["max_request_chars"] == 64000
    assert service["max_output_tokens"] == 12288
    assert service["system_prompt"] == "Translate faithfully."
    assert "new-secret-value" not in json.dumps(state)
    assert config_manager.llm_profiles()["gateway"]["api_key"] == "new-secret-value"
    public_service = next(
        item for item in client.get("/api/config").json()["llm_profiles"] if item["id"] == "gateway"
    )
    assert public_service["model_name"] == "Readable Model"
    assert public_service["max_cues_per_request"] == 60

    keep = client.put(
        "/api/config/llm/services/gateway",
        json={
            "profile": {"model_name": "Updated label"},
            "credential_action": "keep",
        },
    )
    assert keep.status_code == 200
    assert config_manager.llm_profiles()["gateway"]["api_key"] == "new-secret-value"
    assert config_manager.llm_profiles()["gateway"]["max_request_chars"] == 64000

    clear = client.put(
        "/api/config/llm/services/gateway",
        json={"profile": {}, "credential_action": "clear"},
    )
    assert clear.status_code == 200
    assert config_manager.llm_profiles()["gateway"]["api_key"] == ""

    rejected = client.put(
        "/api/config/llm/services/new-service",
        json={"profile": {}, "credential_action": "keep"},
    )
    assert rejected.status_code == 400


def test_translation_services_draft_probe_is_gated_once_and_never_persists(app, config_manager, monkeypatch) -> None:
    import video_subtitle.api.routes.config as config_route

    calls = 0

    class FakeTransport:
        def __init__(self, config):
            self.config = config

        def probe_chat_completion(self):
            nonlocal calls
            calls += 1
            return {"choices": [{"message": {"content": "OK"}}]}

    monkeypatch.setattr(config_route, "RemoteTransport", FakeTransport)
    payload = {
        "profile": {
            "provider": "openai-completions",
            "model_id": "draft-model",
            "base_url": "https://draft.example.test/v1",
            "auth_mode": "bearer",
        },
        "credential_action": "replace",
        "api_key": "draft-secret",
    }
    gated = authenticated_client(app).post("/api/config/llm/services/test", json=payload)
    assert gated.status_code == 200
    assert gated.json()["request_sent"] is False
    assert calls == 0
    assert "draft" not in config_manager.llm_profiles()

    sent = authenticated_client(app).post(
        "/api/config/llm/services/test", json={**payload, "acknowledge_cost": True}
    )
    assert sent.status_code == 200
    assert sent.json()["ok"] is True
    assert sent.json()["request_sent"] is True
    assert calls == 1
    assert "draft-secret" not in json.dumps(sent.json())
    assert "draft" not in config_manager.llm_profiles()


@pytest.mark.parametrize(
    ("profile", "expected_message"),
    [
        (
            {
                "provider": "openai-completions",
                "model_id": "draft-model",
                "base_url": "http://remote.example.test/v1",
                "auth_mode": "none",
            },
            "HTTPS",
        ),
        (
            {
                "provider": "openai-completions",
                "model_id": "draft-model",
                "base_url": "https://draft.example.test/v1",
                "auth_mode": "none",
                "timeout": 0,
            },
            "配置无效",
        ),
        (
            {
                "provider": "openai-completions",
                "model_id": "draft-model",
                "base_url": "https://draft.example.test/v1",
                "auth_mode": "bearer",
            },
            "凭据",
        ),
    ],
)
def test_translation_service_cost_gate_runs_local_validation_without_network(app, profile, expected_message) -> None:
    response = authenticated_client(app).post(
        "/api/config/llm/services/test",
        json={
            "profile": profile,
            "credential_action": "clear",
            "acknowledge_cost": False,
        },
    )

    assert response.status_code == 200
    assert response.json()["request_sent"] is False
    assert response.json()["validation"] == "format_only"
    assert expected_message in response.json()["message"]


def test_translation_service_can_replace_an_inline_key_with_an_environment_reference(app, config_manager) -> None:
    client = authenticated_client(app)
    response = client.put(
        "/api/config/llm/services/env-gateway",
        json={
            "profile": {
                "display_name": "Environment Gateway",
                "provider": "openai-completions",
                "model_id": "environment-model",
                "model_name": "Environment Model",
                "base_url": "https://environment.example.test/v1",
                "auth_mode": "bearer",
                "api_key_env": "VIDEOSUBTITLE_TEST_GATEWAY_KEY",
            },
            "credential_action": "replace",
        },
    )

    assert response.status_code == 200
    service = next(item for item in response.json()["services"] if item["id"] == "env-gateway")
    assert service["credential_source"] == "environment"
    assert service["api_key_configured"] is False
    stored = config_manager.llm_profiles()["env-gateway"]
    assert stored["api_key_env"] == "VIDEOSUBTITLE_TEST_GATEWAY_KEY"
    assert stored["api_key"] == ""

def test_translation_service_probe_accepts_reasoning_only_compatible_response(app, monkeypatch) -> None:
    import video_subtitle.api.routes.config as config_route

    class ReasoningTransport:
        def __init__(self, config):
            self.config = config

        def probe_chat_completion(self):
            return {"choices": [{"message": {"content": None, "reasoning_content": "OK"}}]}

    monkeypatch.setattr(config_route, "RemoteTransport", ReasoningTransport)
    response = authenticated_client(app).post(
        "/api/config/llm/services/test",
        json={
            "profile": {
                "provider": "openai-completions",
                "model_id": "reasoning-model",
                "base_url": "https://reasoning.example.test/v1",
                "auth_mode": "none",
            },
            "credential_action": "clear",
            "acknowledge_cost": True,
        },
    )

    assert response.status_code == 200
    assert response.json()["ok"] is True


def test_global_config_cannot_change_services_or_chain(app, config_manager) -> None:
    client = authenticated_client(app)
    before = config_manager.get()
    updated = client.put("/api/config/global", json={"translation": {"batch_size": 12}})
    assert updated.status_code == 200
    assert config_manager.get()["translation"]["batch_size"] == 12
    assert config_manager.fallback_chain() == before["llm"]["fallback_chain"]

    rejected = client.put(
        "/api/config/global",
        json={"translation": {"primary_profile": "local_ct2_nllb"}},
    )
    assert rejected.status_code == 400
    assert config_manager.fallback_chain() == before["llm"]["fallback_chain"]


def test_translation_services_chain_route_uses_the_atomic_chain_validation(app) -> None:
    client = authenticated_client(app)
    rejected = client.put("/api/config/llm/services/chain", json={"chain": ["missing"]})
    assert rejected.status_code == 400
    state = client.put("/api/config/llm/services/chain", json={"chain": ["deepseek_flash"]})
    assert state.status_code == 200
    assert state.json()["primary_service"] == "deepseek_flash"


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
    client = authenticated_client(app)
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
    client = authenticated_client(app)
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
    client = authenticated_client(app)
    response = client.post("/api/tasks", json={"input_path": str(tmp_path), "kind": "video"})

    assert response.status_code == 200
    assert response.json()["input_type"] == "batch"
    assert created["path"] == tmp_path


def test_create_task_passes_asr_preset_to_registry(app, tmp_path, monkeypatch) -> None:
    created: dict[str, object] = {}

    def fake_create(path, input_type, source_lang=None, glossary=None, **kwargs):
        created["source_lang"] = source_lang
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
    client = authenticated_client(app)
    response = client.post(
        "/api/tasks",
        json={
            "input_path": str(video),
            "kind": "video",
            "asr_preset": "whisperx-silero-optimized",
            "asr_engine": "whisperx",
            "asr_model": "large-v3-turbo",
            "source_language": "ja",
            "workflow_mode": "advanced",
            "content_profile": "jav",
        },
    )

    assert response.status_code == 200
    assert response.json()["progress"]["processed_seconds"] == 12.0
    assert created["asr_preset"] == "whisperx-silero-optimized"
    assert created["asr_engine"] == "whisperx"
    assert created["source_lang"] == "ja"
    assert created["workflow_mode"] == "advanced"
    assert created["content_profile"] == "jav"


def test_standalone_batch_api_propagates_content_profile(app, tmp_path, monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_create(directory, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            batch_id="batch-jav",
            directory=directory,
            status=SimpleNamespace(value="running"),
            total=0,
            completed=0,
            child_task_ids=[],
            error=None,
            content_profile=kwargs["content_profile"],
        )

    import video_subtitle.api.routes.batch as batch_route

    monkeypatch.setattr(batch_route.get_state().batches, "create", fake_create)
    response = authenticated_client(app).post(
        "/api/batch_tasks",
        json={"directory_path": str(tmp_path), "content_profile": "jav"},
    )

    assert response.status_code == 200
    assert captured["content_profile"] == "jav"
    assert response.json()["content_profile"] == "jav"


def test_global_quality_settings_roundtrip_and_glossary_clear(app):
    client = authenticated_client(app)
    response = client.put("/api/config/global", json={"translation": {
        "source_language": "ja", "context_cues": 6, "instructions": "保持口语", "glossary": {"Atlas": "阿特拉斯"},
    }})
    assert response.status_code == 200
    saved = response.json()
    assert saved["asr"]["language"] == saved["translation"]["source_language"] == "ja"
    assert saved["translation"]["context_cues"] == 6
    assert saved["translation"]["instructions"] == "保持口语"
    assert client.get("/api/config").json()["translation"]["glossary"] == {"Atlas": "阿特拉斯"}
    cleared = client.put("/api/config/global", json={"translation": {"glossary": {}}})
    assert cleared.status_code == 200
    assert cleared.json()["translation"]["glossary"] == {}
    assert client.get("/api/config").json()["translation"]["glossary"] == {}


@pytest.mark.parametrize("patch", [{"context_cues": 21}, {"context_cues": True}, {"instructions": "x" * 8001}, {"glossary": {"a": ""}}])
def test_invalid_quality_settings_do_not_mutate_saved_state(app, patch):
    client = authenticated_client(app)
    before = client.get("/api/config").json()["translation"]
    response = client.put("/api/config/global", json={"translation": patch})
    assert response.status_code == 400
    assert client.get("/api/config").json()["translation"] == before


def test_task_api_inherits_saved_glossary_and_allows_explicit_empty(app, config_manager, tmp_path, monkeypatch):
    from video_subtitle.api.deps import get_state
    from video_subtitle.services.task_service import TaskService
    source = tmp_path / "glossary.srt"
    source.write_text("1\n00:00:00,000 --> 00:00:01,000\nAtlas\n", encoding="utf-8")
    config_manager.update({"translation": {"glossary": {"Atlas": "阿特拉斯"}}})
    seen = []
    def capture(self, path, language, glossary, callbacks):
        seen.append(glossary)
        raise RuntimeError("test stops before remote request")
    monkeypatch.setattr(TaskService, "run_subtitle", capture)
    client = authenticated_client(app)
    for extra in ({}, {"glossary": {}}):
        response = client.post("/api/tasks", json={"input_path": str(source), **extra})
        assert response.status_code == 200
        get_state().tasks.get(response.json()["task_id"]).thread.join(timeout=5)
    assert seen == [{"Atlas": "阿特拉斯"}, {}]
