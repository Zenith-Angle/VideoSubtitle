from __future__ import annotations

import pytest

from video_subtitle.infra.errors import ProviderError, ProviderUnavailableError, TranslationInterrupted
from video_subtitle.infra.models import TranslationRequest, TranslationResponse
from video_subtitle.infra.translation_clients import (
    FallbackTranslationClient,
    OpenAICompatibleClient,
    OpenAICompatibleConfig,
    _format_numbered_prompt,
    _parse_numbered_response,
)


class FakeClient:
    def __init__(self, name: str, response: TranslationResponse | None = None, error: Exception | None = None) -> None:
        self.name = name
        self.response = response
        self.error = error
        self.called = False

    def translate_batch(self, request: TranslationRequest, *, check_interrupt=None) -> TranslationResponse:
        self.called = True
        if check_interrupt:
            check_interrupt()
        if self.error:
            raise self.error
        assert self.response is not None
        return self.response


def test_parse_numbered_response_accepts_dot_and_ideographic_comma() -> None:
    content = "1. 你好\n2、世界"

    assert _parse_numbered_response(content, 2) == ["你好", "世界"]


def test_parse_numbered_response_fills_missing_items() -> None:
    content = "1. 你好\n3. 再见"

    assert _parse_numbered_response(content, 3) == ["你好", "", "再见"]


def test_format_numbered_prompt_includes_glossary_context_and_items() -> None:
    request = TranslationRequest(
        texts=["こんにちは"],
    )
    options = request.options.__class__(
        source_language="ja",
        target_language="zh",
        extra={
            "glossary": {"優田": "优田"},
            "context": [{"id": 1, "text": "前一句"}, {"id": 2, "text": "こんにちは"}],
            "max_context_chars": 100,
            "style": "literal",
        },
    )

    prompt = _format_numbered_prompt(["こんにちは"], options)

    assert "术语表" in prompt
    assert "優田 → 优田" in prompt
    assert "前文参考" in prompt
    assert "前一句" in prompt
    assert "こんにちは" in prompt


def test_format_numbered_prompt_requests_cleanup_before_translation() -> None:
    prompt = _format_numbered_prompt(["えっと、こんにちは"], TranslationRequest(texts=[]).options)

    assert "先做字幕校对式文本整理" in prompt
    assert "不能改变条数" in prompt
    assert "合并、拆分" in prompt
    assert "时间轴" in prompt


def test_fallback_client_uses_next_provider_after_provider_error() -> None:
    first = FakeClient("bad", error=ProviderUnavailableError("missing"))
    second = FakeClient("ok", response=TranslationResponse(["你好"], provider="ok", model="m"))
    client = FallbackTranslationClient([first, second])

    response = client.translate_batch(TranslationRequest(texts=["hello"]))

    assert response.translations == ["你好"]
    assert first.called is True
    assert second.called is True
    assert [attempt.ok for attempt in client.last_attempts] == [False, True]


def test_fallback_client_rejects_wrong_translation_count() -> None:
    bad = FakeClient("bad", response=TranslationResponse(["only-one"], provider="bad"))
    client = FallbackTranslationClient([bad])

    with pytest.raises(ProviderError, match="所有翻译 fallback 均失败"):
        client.translate_batch(TranslationRequest(texts=["a", "b"]))


def test_fallback_client_does_not_swallow_interrupts() -> None:
    bad = FakeClient("bad", error=TranslationInterrupted("stop"))
    ok = FakeClient("ok", response=TranslationResponse(["你好"], provider="ok"))
    client = FallbackTranslationClient([bad, ok])

    with pytest.raises(TranslationInterrupted):
        client.translate_batch(TranslationRequest(texts=["hello"]))
    assert ok.called is False


def test_openai_compatible_deepseek_v4_payload_sends_thinking(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "choices": [
                    {
                        "message": {"content": "1. 你好"},
                        "finish_reason": "stop",
                    }
                ]
            }

    def fake_post(url, headers=None, json=None, timeout=None):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr("video_subtitle.infra.translation_clients.httpx.post", fake_post)
    client = OpenAICompatibleClient(
        OpenAICompatibleConfig(
            base_url="https://api.deepseek.com",
            api_key="sk-test",
            model="deepseek-v4-flash",
            thinking="disabled",
        )
    )

    response = client.translate_batch(TranslationRequest(texts=["hello"]))

    assert response.translations == ["你好"]
    assert captured["url"] == "https://api.deepseek.com/chat/completions"
    assert captured["json"]["model"] == "deepseek-v4-flash"  # type: ignore[index]
    assert captured["json"]["thinking"] == {"type": "disabled"}  # type: ignore[index]
