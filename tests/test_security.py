from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from video_subtitle.api.routes.config import API_KEY_MASK
from video_subtitle.api.security import resolve_session_token


def _authenticated_client(app, *, origin: str | None = None) -> TestClient:
    headers = {"X-VideoSubtitle-Token": app.state.session_security.token}
    if origin:
        headers["Origin"] = origin
    return TestClient(app, headers=headers)


def test_session_token_file_is_private_and_reused(tmp_path) -> None:
    path = tmp_path / "session.token"

    first = resolve_session_token(token_file=path)
    second = resolve_session_token(token_file=path)

    assert len(first) >= 32
    assert second == first
    assert path.read_text(encoding="utf-8") == first


def test_short_explicit_session_token_is_rejected() -> None:
    with pytest.raises(ValueError):
        resolve_session_token("too-short")


def test_sensitive_api_requires_session_token(app) -> None:
    client = TestClient(app)

    assert client.get("/api/health").status_code == 200
    assert client.get("/api/config").status_code == 401
    assert client.post("/api/tasks", json={}).status_code == 401


def test_session_bootstrap_rejects_untrusted_origin(app) -> None:
    client = TestClient(app)

    denied = client.get(
        "/api/session",
        headers={"Origin": "https://attacker.invalid", "Sec-Fetch-Site": "cross-site"},
    )
    allowed = client.get(
        "/api/session",
        headers={"Origin": "http://testserver", "Sec-Fetch-Site": "same-origin"},
    )

    assert denied.status_code == 403
    assert allowed.status_code == 200
    assert allowed.json()["token"] == app.state.session_security.token
    assert allowed.headers["cache-control"] == "no-store"


def test_authenticated_request_still_rejects_untrusted_origin(app) -> None:
    client = _authenticated_client(app, origin="https://attacker.invalid")

    assert client.get("/api/config").status_code == 403


def test_host_and_cors_are_restricted(app) -> None:
    client = TestClient(app)

    assert client.get("/api/health", headers={"Host": "attacker.invalid"}).status_code == 400
    preflight = client.options(
        "/api/config",
        headers={
            "Origin": "http://127.0.0.1:5173",
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "X-VideoSubtitle-Token",
        },
    )
    assert preflight.status_code == 200
    assert preflight.headers["access-control-allow-origin"] == "http://127.0.0.1:5173"


def test_websocket_requires_first_frame_authentication(app) -> None:
    client = TestClient(app)

    with client.websocket_connect("/api/logs/ws") as websocket:
        websocket.send_json({"type": "authenticate", "token": app.state.session_security.token})
        assert websocket.receive_json() == {"type": "authenticated"}

    with pytest.raises(WebSocketDisconnect) as denied:
        with client.websocket_connect("/api/logs/ws") as websocket:
            websocket.send_json({"type": "authenticate", "token": "x" * 32})
            websocket.receive_json()
    assert denied.value.code == 4401


def test_config_responses_redact_keys_and_masked_update_preserves_secret(app, config_manager) -> None:
    secret = "unit-test-secret-value"
    config_manager.update(
        {
            "llm": {
                "profiles": {
                    "deepseek_flash": {
                        **config_manager.llm_profiles()["deepseek_flash"],
                        "api_key": secret,
                    }
                }
            }
        }
    )
    client = _authenticated_client(app)

    response = client.get("/api/config")
    assert response.status_code == 200
    payload = response.json()
    assert secret not in json.dumps(payload)
    profile = next(item for item in payload["llm_profiles"] if item["id"] == "deepseek_flash")
    assert profile["api_key"] == API_KEY_MASK
    assert profile["api_key_configured"] is True

    saved = client.put("/api/config", json=payload)
    assert saved.status_code == 200
    assert config_manager.llm_profiles()["deepseek_flash"]["api_key"] == secret
    assert secret not in saved.text


def test_reveal_endpoint_is_removed(app) -> None:
    client = _authenticated_client(app)

    assert client.get("/api/config/llm/profiles/deepseek_flash/reveal").status_code == 404
