from __future__ import annotations

import pytest
import httpx

from video_subtitle.infra.completion_clients import (
    CompletionValidationError,
    CompletionResponse,
    FallbackCompletionClient,
    OpenAICompletionConfig,
    OpenAICompatibleCompletionClient,
    build_completion_client,
)
from video_subtitle.infra.errors import ProviderUnavailableError
from video_subtitle.infra.errors import TranslationInterrupted
from video_subtitle.infra.remote_transport import RemoteTransport, RemoteTransportConfig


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


def test_build_completion_supports_no_auth_and_environment_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_COMPAT_KEY", "environment-key")
    client = build_completion_client(
        {
            "llm": {
                "fallback_chain": ["no_auth", "from_env"],
                "profiles": {
                    "no_auth": {"provider": "openai", "base_url": "https://local.example.test", "model": "m", "auth_mode": "none"},
                    "from_env": {
                        "provider": "openai",
                        "base_url": "https://api.example.test",
                        "model": "m",
                        "api_key": "configured-key",
                        "api_key_env": "OPENAI_COMPAT_KEY",
                    },
                },
            }
        }
    )
    assert [item.config.auth_mode for item in client.clients] == ["none", "bearer"]
    assert client.clients[0].config.api_key == ""
    assert client.clients[1].config.api_key == "environment-key"


def test_environment_key_reference_does_not_fall_back_to_stored_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MISSING_REMOTE_KEY", raising=False)
    warnings: list[str] = []

    client = build_completion_client(
        {
            "llm": {
                "fallback_chain": ["remote"],
                "profiles": {
                    "remote": {
                        "provider": "openai-completions",
                        "base_url": "https://api.example.test",
                        "model": "m",
                        "api_key": "legacy-stored-key",
                        "api_key_env": "MISSING_REMOTE_KEY",
                    }
                },
            }
        },
        warnings,
    )

    assert client.clients == []
    assert any("缺少 api_key" in warning for warning in warnings)
    assert "legacy-stored-key" not in " ".join(warnings)


def test_openai_completion_returns_raw_text_and_redacts_http_error() -> None:
    transport = RemoteTransport(
        RemoteTransportConfig("https://llm.example.test", "sk-test", "model"),
        transport=httpx.MockTransport(lambda request: httpx.Response(500, text="Bearer sk-test should not be emitted")),
    )
    client = OpenAICompatibleCompletionClient(
        OpenAICompletionConfig("https://llm.example.test", "sk-test", "model"), remote_transport=transport
    )
    with pytest.raises(ProviderUnavailableError) as exc:
        client.complete("hello")
    assert "sk-test" not in str(exc.value)
    assert client.last_transport_attempts == 3
    assert client.last_transport_status == 500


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


def test_validated_fallback_rejects_structurally_invalid_success_before_using_next_provider() -> None:
    class Invalid:
        name = "invalid"
        profile_id = "invalid-profile"
        config = type("Config", (), {"model": "invalid-model"})()

        def complete(self, *args, **kwargs):
            return CompletionResponse('{"cues":[]}', "invalid", "invalid-model")

    class Valid:
        name = "valid"
        profile_id = "valid-profile"
        config = type("Config", (), {"model": "valid-model"})()

        def complete(self, *args, **kwargs):
            return CompletionResponse('{"cues":[{"id":1}]}', "valid", "valid-model")

    client = FallbackCompletionClient([Invalid(), Valid()])

    response = client.complete_validated(
        "prompt",
        validator=lambda item: (
            None
            if '"id":1' in item.text
            else (_ for _ in ()).throw(CompletionValidationError("missing core cue"))
        ),
        attempt_context="translation chunk 1/1",
    )

    assert response.provider == "valid"
    assert [attempt.ok for attempt in client.last_attempts] == [False, True]
    assert client.last_attempts[0].profile_id == "invalid-profile"
    assert client.last_attempts[0].category == "validation"
    assert client.last_attempts[0].context == "translation chunk 1/1"


@pytest.mark.parametrize("failure", [RuntimeError("programming failure"), TranslationInterrupted("cancelled")])
def test_validated_fallback_does_not_swallow_programming_errors_or_cancellation(failure: Exception) -> None:
    calls: list[str] = []

    class Failing:
        name = "failing"

        def complete(self, *args, **kwargs):
            calls.append("failing")
            raise failure

    class ShouldNotRun:
        name = "should-not-run"

        def complete(self, *args, **kwargs):
            calls.append("should-not-run")
            return CompletionResponse("{}", self.name)

    client = FallbackCompletionClient([Failing(), ShouldNotRun()])

    with pytest.raises(type(failure), match=str(failure)):
        client.complete_validated("prompt", validator=lambda response: response)

    assert calls == ["failing"]


def test_openai_completion_sends_full_request_overrides_once() -> None:
    captured: list[dict] = []

    class Transport:
        def post_chat_completion(self, payload, *, headers, timeout):
            captured.append({"json": payload, "headers": headers, "timeout": timeout})
            return {"choices": [{"message": {"content": "{\"changes\":[]}"}, "finish_reason": "stop"}]}

    client = OpenAICompatibleCompletionClient(
        OpenAICompletionConfig("https://llm.example.test", "sk-test", "model"), remote_transport=Transport()
    )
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


def test_openai_completion_uses_profile_request_defaults_without_call_overrides() -> None:
    captured: list[dict] = []

    class Transport:
        def post_chat_completion(self, payload, *, headers, timeout):
            captured.append({"json": payload, "timeout": timeout})
            return {"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}]}

    client = OpenAICompatibleCompletionClient(
        OpenAICompletionConfig(
            "https://llm.example.test",
            "sk-test",
            "model",
            timeout=77,
            thinking="disabled",
            reasoning_effort="high",
            max_output_tokens=12_288,
        ),
        remote_transport=Transport(),
    )

    client.complete("prompt", response_format={"type": "json_object"})

    assert captured[0]["json"]["max_tokens"] == 12_288
    assert captured[0]["json"]["thinking"] == {"type": "disabled"}
    assert "reasoning_effort" not in captured[0]["json"]
    assert captured[0]["timeout"] == 77


def test_openai_completion_rejects_truncated_response() -> None:
    class Transport:
        def post_chat_completion(self, payload, *, headers, timeout):
            return {"choices": [{"message": {"content": "{}"}, "finish_reason": "length"}]}

    client = OpenAICompatibleCompletionClient(
        OpenAICompletionConfig("https://llm.example.test", "sk-test", "model"), remote_transport=Transport()
    )
    with pytest.raises(ProviderUnavailableError, match="finish_reason=length"):
        client.complete("prompt")


def test_profile_prompt_is_sent_before_pipeline_contract():
    calls = []
    class CaptureTransport:
        def post_chat_completion(self, payload, **kwargs):
            calls.append(payload)
            return {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
    chain = build_completion_client({"llm": {"fallback_chain": ["gateway"], "profiles": {"gateway": {
        "provider": "openai-completions", "base_url": "https://example.test", "model": "test",
        "auth_mode": "none", "system_prompt": "Preserve names.",
    }}}})
    client = chain.clients[0]
    client._remote_transport = CaptureTransport()
    client.complete("input", system_prompt="Return exact cue IDs as JSON.")
    assert calls[0]["messages"][0] == {"role": "system", "content": "Preserve names.\n\nReturn exact cue IDs as JSON."}


def test_thinking_truncation_recovers_once_without_changing_saved_budget():
    class Transport:
        def __init__(self): self.payloads = []
        def post_chat_completion(self, payload, **kwargs):
            self.payloads.append(payload)
            if len(self.payloads) == 1:
                return {"choices": [{"finish_reason": "length", "message": {"content": ""}}],
                        "usage": {"completion_tokens": 8192}}
            return {"choices": [{"finish_reason": "stop", "message": {"content": '{"cues": []}'}}]}
    transport = Transport()
    config = OpenAICompletionConfig('https://example.test', 'key', 'model', thinking='enabled', reasoning_effort='max')
    client = OpenAICompatibleCompletionClient(config, remote_transport=transport)
    chain = FallbackCompletionClient([client])
    chain.complete('translate')
    assert len(chain.last_attempts) == 2
    assert chain.warnings
    chain.complete('next chunk')
    assert len(transport.payloads) == 3
    assert all(p['max_tokens'] == 8192 for p in transport.payloads)
    assert transport.payloads[1]['thinking'] == {'type': 'disabled'}
    assert 'reasoning_effort' not in transport.payloads[1]
    assert transport.payloads[2]['thinking'] == {'type': 'disabled'}
    assert config.thinking == 'enabled'
    assert chain.usage_totals['completion_tokens'] == 8192


def test_unavailable_fallback_does_not_hide_repairable_primary_output():
    from video_subtitle.infra.completion_clients import CompletionRetryableError
    class Primary:
        name = "primary"
        def complete(self, *args, **kwargs): return CompletionResponse("bad", self.name)
    class Offline:
        name = "offline"
        def complete(self, *args, **kwargs): raise ProviderUnavailableError("HTTP 503")
    def invalid(response): raise CompletionValidationError("missing cues")
    chain = FallbackCompletionClient([Primary(), Offline()])
    with pytest.raises(CompletionRetryableError):
        chain.complete_validated("translate", validator=invalid)
    assert len(chain.last_attempts) == 2
    with pytest.raises(ProviderUnavailableError) as error:
        FallbackCompletionClient([Offline()]).complete("translate")
    assert not isinstance(error.value, CompletionRetryableError)
def test_completion_response_exposes_safe_reasoning_metadata_without_text():
    response = CompletionResponse(
        '{"ok":true}',
        "remote",
        "model",
        {"choices": [{"message": {"content": '{"ok":true}', "reasoning_content": "private decision"}}]},
        "stop",
    )

    metadata = response.reasoning_metadata()

    assert metadata["available"] is True
    assert metadata["characters"] == len("private decision")
    assert "private decision" not in metadata
