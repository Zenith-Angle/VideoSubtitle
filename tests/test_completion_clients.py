from __future__ import annotations

import pytest

from video_subtitle.infra.completion_clients import (
    CompletionResponse,
    FallbackCompletionClient,
    OpenAICompletionConfig,
    OpenAICompatibleCompletionClient,
    build_completion_client,
)
from video_subtitle.infra.errors import ProviderUnavailableError


def test_build_completion_skips_translation_only_profiles_without_key_leak() -> None:
    warnings: list[str] = []
    client = build_completion_client(
        {
            "llm": {
                "fallback_chain": ["ct2", "google", "good"],
                "profiles": {
                    "ct2": {"provider": "local_ct2", "model_id": "m"},
                    "google": {"provider": "google", "api_key": "secret"},
                    "good": {"provider": "ollama", "model": "qwen2.5"},
                },
            }
        },
        warnings,
    )
    assert len(client.clients) == 1
    assert "secret" not in " ".join(warnings)
    assert any("google" in item for item in warnings)


def test_build_completion_skips_openai_profile_without_api_key() -> None:
    warnings: list[str] = []
    client = build_completion_client(
        {
            "llm": {
                "fallback_chain": ["missing_key"],
                "profiles": {
                    "missing_key": {
                        "provider": "openai-completions",
                        "base_url": "https://example.invalid",
                        "model_id": "test-model",
                        "api_key": "",
                    }
                },
            }
        },
        warnings,
    )

    assert client.clients == []
    assert any("缺少 api_key" in warning for warning in warnings)


def test_openai_completion_returns_raw_text_and_redacts_http_error(monkeypatch: pytest.MonkeyPatch) -> None:
    class Response:
        def raise_for_status(self) -> None:
            raise RuntimeError("Bearer sk-test should not be emitted")

        def json(self):
            return {}

    monkeypatch.setattr("video_subtitle.infra.completion_clients.httpx.post", lambda *args, **kwargs: Response())
    client = OpenAICompatibleCompletionClient(OpenAICompletionConfig("http://llm", "sk-test", "model"))
    with pytest.raises(ProviderUnavailableError) as exc:
        client.complete("hello")
    assert "sk-test" not in str(exc.value)


def test_fallback_completion_uses_next_provider() -> None:
    class Bad:
        name = "bad"
        config = type("Config", (), {"model": "bad"})()

        def complete(self, *args, **kwargs):
            raise ProviderUnavailableError("offline")

    class Good:
        name = "good"
        config = type("Config", (), {"model": "m"})()

        def complete(self, *args, **kwargs):
            return CompletionResponse("{\"ok\":true}", "good", "m")

    client = FallbackCompletionClient([Bad(), Good()])
    response = client.complete("prompt")
    assert response.text == '{"ok":true}'
    assert [attempt.ok for attempt in client.last_attempts] == [False, True]


def test_openai_completion_sends_full_request_overrides_once(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[dict] = []

    class Response:
        def raise_for_status(self) -> None:
            return None

        def json(self):
            return {"choices": [{"message": {"content": "{\"changes\":[]}"}, "finish_reason": "stop"}]}

    def post(*args, **kwargs):
        captured.append(kwargs)
        return Response()

    monkeypatch.setattr("video_subtitle.infra.completion_clients.httpx.post", post)
    client = OpenAICompatibleCompletionClient(OpenAICompletionConfig("http://llm", "sk-test", "model"))
    response = client.complete(
        "prompt",
        max_tokens=8192,
        response_format={"type": "json_object"},
        thinking="enabled",
        reasoning_effort="max",
        timeout=900,
    )

    assert response.finish_reason == "stop"
    assert len(captured) == 1
    assert captured[0]["json"]["max_tokens"] == 8192
    assert captured[0]["json"]["response_format"] == {"type": "json_object"}
    assert captured[0]["json"]["thinking"] == {"type": "enabled"}
    assert captured[0]["json"]["reasoning_effort"] == "max"
    assert captured[0]["timeout"] == 900


def test_openai_completion_rejects_truncated_response(monkeypatch: pytest.MonkeyPatch) -> None:
    class Response:
        def raise_for_status(self) -> None:
            return None

        def json(self):
            return {"choices": [{"message": {"content": "{}"}, "finish_reason": "length"}]}

    monkeypatch.setattr("video_subtitle.infra.completion_clients.httpx.post", lambda *args, **kwargs: Response())
    client = OpenAICompatibleCompletionClient(OpenAICompletionConfig("http://llm", "sk-test", "model"))
    with pytest.raises(ProviderUnavailableError, match="finish_reason=length"):
        client.complete("prompt")
