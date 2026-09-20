from __future__ import annotations

from datetime import datetime, timedelta, timezone

import httpx
import pytest

from video_subtitle.infra.remote_transport import RemoteTransport, RemoteTransportConfig, RemoteTransportError


def _transport(handler, **config_overrides) -> RemoteTransport:
    values = {
        "base_url": "https://api.example.test/v1",
        "api_key": "sk-secret-value",
        "model": "test-model",
        **config_overrides,
    }
    config = RemoteTransportConfig(**values)
    return RemoteTransport(config, transport=httpx.MockTransport(handler), jitter=lambda: 0)


@pytest.mark.parametrize(
    "url",
    [
        "",
        "ftp://example.test",
        "https://user:secret@example.test",
        "https://example.test/v1?token=secret",
        "https://example.test/v1#fragment",
        "https://example.test\\v1",
        "https://example.test/v1/chat/completions",
    ],
)
def test_remote_transport_rejects_unsafe_or_complete_endpoint_urls(url: str) -> None:
    with pytest.raises(RemoteTransportError):
        RemoteTransport(RemoteTransportConfig(base_url=url, api_key="key"))


def test_remote_transport_preserves_subpath_and_requires_explicit_local_http() -> None:
    secure = RemoteTransport(RemoteTransportConfig(base_url="https://api.example.test/vendor/v1", api_key="key"))
    assert secure.endpoint == "https://api.example.test/vendor/v1/chat/completions"

    with pytest.raises(RemoteTransportError):
        RemoteTransport(RemoteTransportConfig(base_url="http://127.0.0.1:8080", api_key="key"))
    local = RemoteTransport(
        RemoteTransportConfig(base_url="http://127.0.0.1:8080/api", api_key="key", allow_insecure_http=True)
    )
    assert local.endpoint == "http://127.0.0.1:8080/api/chat/completions"
    with pytest.raises(RemoteTransportError):
        RemoteTransport(
            RemoteTransportConfig(base_url="http://remote.example.test", api_key="key", allow_insecure_http=True)
        )


def test_remote_transport_sends_bearer_only_when_configured() -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json={"choices": []})

    _transport(handler).post_chat_completion({"model": "m"})
    _transport(handler, api_key="", auth_mode="none").post_chat_completion(
        {"model": "m"}, headers={"authorization": "Bearer ignored"}
    )
    assert captured[0].headers["Authorization"] == "Bearer sk-secret-value"
    assert "Authorization" not in captured[1].headers


def test_remote_transport_rejects_redirect_without_following_it() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(302, headers={"Location": "https://other.example.test"})

    with pytest.raises(RemoteTransportError, match="重定向"):
        _transport(handler, request_retries=3).post_chat_completion({"model": "m"})
    assert calls == 1


def test_remote_transport_retries_connect_and_retryable_server_errors() -> None:
    attempts = 0
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ConnectError("sk-secret-value", request=request)
        if attempts == 2:
            return httpx.Response(503)
        return httpx.Response(200, json={"ok": True})

    client = _transport(handler, request_retries=2)
    client._sleep = sleeps.append
    assert client.post_chat_completion({"model": "m"}) == {"ok": True}
    assert attempts == 3
    assert sleeps == [0.5, 1.0]
    assert client.last_attempts == 3
    assert client.last_status_code == 200


def test_remote_transport_honors_retry_after_seconds_and_http_date() -> None:
    sleeps: list[float] = []
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"Retry-After": "2"})
        return httpx.Response(200, json={"ok": True})

    client = _transport(handler, request_retries=1)
    client._sleep = sleeps.append
    assert client.post_chat_completion({"model": "m"}) == {"ok": True}
    assert sleeps == [2.0]

    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    date = (now + timedelta(seconds=5)).strftime("%a, %d %b %Y %H:%M:%S GMT")
    dated_client = _transport(handler, request_retries=1)
    dated_client._clock = lambda: now.timestamp()
    assert dated_client._backoff(0, date) == 5.0
    assert RemoteTransport._backoff(client, 0, "999") == 60.0


def test_remote_transport_does_not_retry_client_or_read_timeout_and_redacts() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("Bearer sk-secret-value body: sensitive", request=request)

    with pytest.raises(RemoteTransportError) as exc:
        _transport(handler, request_retries=4).post_chat_completion({"model": "m"})
    assert calls == 1
    assert "sk-secret-value" not in str(exc.value)
    assert "sensitive" not in str(exc.value)


def test_remote_transport_does_not_retry_unauthorized_or_expose_response_body() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(401, text="Bearer sk-secret-value response body")

    with pytest.raises(RemoteTransportError) as exc:
        _transport(handler, request_retries=4).post_chat_completion({"model": "m"})
    assert calls == 1
    assert "sk-secret-value" not in str(exc.value)
    assert "response body" not in str(exc.value)


def test_remote_transport_none_auth_allows_no_key_and_bearer_rejects_it() -> None:
    with pytest.raises(RemoteTransportError, match="缺少 api_key"):
        RemoteTransport(RemoteTransportConfig(base_url="https://api.example.test", api_key=""))

    client = _transport(lambda request: httpx.Response(200, json={"ok": True}), api_key="", auth_mode="none")
    assert client.post_chat_completion({"model": "m"}) == {"ok": True}


def test_remote_transport_limits_success_response_before_json_parsing() -> None:
    client = _transport(
        lambda request: httpx.Response(200, content=b'{"body":"' + b"x" * 64 + b'"}'),
        response_max_bytes=32,
    )

    with pytest.raises(RemoteTransportError, match="响应过大") as exc:
        client.post_chat_completion({"model": "m"})

    assert "x" * 16 not in str(exc.value)


def test_remote_transport_explains_html_success_as_a_probable_base_url_error() -> None:
    client = _transport(
        lambda request: httpx.Response(
            200,
            headers={"Content-Type": "text/html; charset=utf-8"},
            text="<html>gateway landing page</html>",
        )
    )

    with pytest.raises(RemoteTransportError, match="Base URL") as exc:
        client.post_chat_completion({"model": "m"})

    assert "gateway landing page" not in str(exc.value)


def test_probe_chat_completion_uses_a_small_reasoning_compatible_budget() -> None:
    captured_payload: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_payload.update(__import__("json").loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"reasoning_content": "OK"}}]})

    _transport(handler).probe_chat_completion()

    assert captured_payload["stream"] is False
    assert captured_payload["max_tokens"] == 8
