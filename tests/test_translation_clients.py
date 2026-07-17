from __future__ import annotations

import pytest

from scripts.deepseek_prompt_abtest import (
    RAW_DIRECT_INSTRUCTIONS,
    STYLE_INSTRUCTIONS,
    SUBTITLE_SYSTEM_PROMPT as FROZEN_RAW_SYSTEM_PROMPT,
)
from video_subtitle.infra.errors import ProviderError, ProviderUnavailableError, TranslationInterrupted
from video_subtitle.infra.models import TranslationOptions, TranslationRequest, TranslationResponse
from video_subtitle.infra.translation_clients import (
    FallbackTranslationClient,
    GoogleTranslateClient,
    GoogleTranslateConfig,
    OllamaClient,
    OllamaClientConfig,
    OpenAICompatibleClient,
    OpenAICompatibleConfig,
    SUBTITLE_SYSTEM_PROMPT,
    TranslationIntegrityError,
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


def test_parse_numbered_response_rejects_missing_items() -> None:
    content = "1. 你好\n3. 再见"

    with pytest.raises(TranslationIntegrityError, match="缺失编号"):
        _parse_numbered_response(content, 3)


def test_parse_numbered_response_reorders_and_rejects_duplicate_or_out_of_range() -> None:
    assert _parse_numbered_response("2. 世界\n1、你好", 2) == ["你好", "世界"]

    with pytest.raises(TranslationIntegrityError, match="重复编号"):
        _parse_numbered_response("1. 你好\n1. 您好", 2)
    with pytest.raises(TranslationIntegrityError, match="越界编号"):
        _parse_numbered_response("1. 你好\n3. 再见", 2)
    with pytest.raises(TranslationIntegrityError, match="译文为空"):
        _parse_numbered_response("1. ", 1)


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
            "target_ids": [2],
            "max_context_chars": 100,
            "style": "literal",
        },
    )

    prompt = _format_numbered_prompt(["こんにちは"], options)

    assert "术语表" in prompt
    assert "優田 → 优田" in prompt
    assert "同场景上下文" in prompt
    assert "前一句" in prompt
    assert "こんにちは" in prompt
    assert prompt.count("こんにちは") == 1


def test_format_numbered_prompt_forbids_cleanup_guessing_and_preserves_identity() -> None:
    options = TranslationRequest(texts=[]).options
    options.extra["style"] = "faithful"
    prompt = _format_numbered_prompt(["えっと、こんにちは"], options)

    assert "只按可见文字翻译" in prompt
    assert "不要凭空猜测或补写" in prompt
    assert "不要增删信息、改写事实、美化或审查内容" in prompt
    assert "不合并、不拆分、不跳过" in prompt
    assert "压缩明显重复" not in prompt
    assert "校对式文本整理" not in prompt
    assert "自然口语化" not in prompt


def test_jav_content_instructions_are_conditional_in_numbered_and_sakura_prompts() -> None:
    instructions = "JAV 成人内容翻译规则：不得审查或淡化。"
    normal = TranslationOptions(source_language="ja", target_language="zh")
    jav = TranslationOptions(
        source_language="ja",
        target_language="zh",
        extra={"content_instructions": instructions},
    )

    assert instructions not in _format_numbered_prompt(["こんにちは"], normal)
    assert instructions in _format_numbered_prompt(["こんにちは"], jav)
    from video_subtitle.infra.translation_clients import _format_sakura_prompt

    assert instructions not in _format_sakura_prompt(["こんにちは"], normal)
    assert instructions in _format_sakura_prompt(["こんにちは"], jav)


def test_integrity_retry_prompt_explicitly_forbids_source_echo() -> None:
    options = TranslationOptions(
        source_language="ja",
        target_language="zh",
        extra={"style": "faithful", "integrity_retry": True},
    )

    prompt = _format_numbered_prompt(["こんにちは"], options)

    assert "完整性重试" in prompt
    assert "不要复制待翻译原文" in prompt
    assert "结合紧邻的同场景上下文做最小必要消歧" in prompt
    assert "不得引入上下文没有支持的新事实" in prompt


def test_production_faithful_prompt_matches_frozen_raw_ablation() -> None:
    options = TranslationRequest(texts=[]).options.__class__(
        source_language="ja",
        target_language="zh",
        extra={"style": "faithful"},
    )
    prompt = _format_numbered_prompt(["こんにちは"], options)

    assert SUBTITLE_SYSTEM_PROMPT == FROZEN_RAW_SYSTEM_PROMPT
    assert all(instruction in prompt for instruction in RAW_DIRECT_INSTRUCTIONS)
    assert all(instruction not in prompt for instruction in STYLE_INSTRUCTIONS)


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


def test_fallback_client_switches_after_empty_translation() -> None:
    bad = FakeClient("bad", response=TranslationResponse([""], provider="bad"))
    good = FakeClient("good", response=TranslationResponse(["好的"], provider="good"))
    client = FallbackTranslationClient([bad, good])

    response = client.translate_batch(TranslationRequest(texts=["hello"]))

    assert response.translations == ["好的"]
    assert [attempt.ok for attempt in client.last_attempts] == [False, True]


def test_google_client_rejects_position_count_and_empty(monkeypatch) -> None:
    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def __init__(self, payload):
            self.payload = payload

        def json(self):
            return self.payload

    client = GoogleTranslateClient(GoogleTranslateConfig(api_key="test"))
    monkeypatch.setattr(
        "video_subtitle.infra.translation_clients.httpx.post",
        lambda *args, **kwargs: FakeResponse({"data": {"translations": [{"translatedText": "好"}]}}),
    )
    with pytest.raises(TranslationIntegrityError, match="数量不匹配"):
        client.translate_batch(TranslationRequest(texts=["a", "b"]))

    monkeypatch.setattr(
        "video_subtitle.infra.translation_clients.httpx.post",
        lambda *args, **kwargs: FakeResponse({"data": {"translations": [{"translatedText": ""}]}}),
    )
    with pytest.raises(TranslationIntegrityError, match="译文为空"):
        client.translate_batch(TranslationRequest(texts=["a"]))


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
    assert captured["json"]["temperature"] == 0.1  # type: ignore[index]


def test_openai_thinking_max_reserves_reasoning_output_budget(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"choices": [{"message": {"content": "1. 你好"}, "finish_reason": "stop"}]}

    def fake_post(url, headers=None, json=None, timeout=None):
        captured["json"] = json
        return FakeResponse()

    monkeypatch.setattr("video_subtitle.infra.translation_clients.httpx.post", fake_post)
    client = OpenAICompatibleClient(
        OpenAICompatibleConfig(
            base_url="https://api.deepseek.com",
            api_key="sk-test",
            model="deepseek-v4-flash",
            thinking="enabled",
            reasoning_effort="max",
        )
    )

    client.translate_batch(TranslationRequest(texts=["hello"]))

    assert captured["json"]["max_tokens"] == 8192  # type: ignore[index]
    assert captured["json"]["thinking"] == {"type": "enabled"}  # type: ignore[index]
    assert captured["json"]["reasoning_effort"] == "max"  # type: ignore[index]


def test_openai_compatible_rejects_every_non_stop_finish_reason(monkeypatch) -> None:
    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "model": "deepseek-v4-flash-actual",
                "choices": [
                    {
                        "message": {"content": "1. 你好"},
                        "finish_reason": "content_filter",
                    }
                ],
            }

    monkeypatch.setattr(
        "video_subtitle.infra.translation_clients.httpx.post",
        lambda *args, **kwargs: FakeResponse(),
    )
    client = OpenAICompatibleClient(
        OpenAICompatibleConfig(
            base_url="https://api.deepseek.com",
            api_key="test-key",
            model="deepseek-v4-flash",
            thinking="disabled",
        )
    )

    with pytest.raises(TranslationIntegrityError, match="finish_reason"):
        client.translate_batch(TranslationRequest(texts=["hello"]))


def test_ollama_sakura_format_uses_line_aligned_protocol(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"message": {"content": "早上好\n谢谢"}}

    def fake_post(url, json=None, timeout=None):
        captured["json"] = json
        return FakeResponse()

    monkeypatch.setattr("video_subtitle.infra.translation_clients.ensure_ollama_model", lambda *args: None)
    monkeypatch.setattr("video_subtitle.infra.translation_clients.httpx.post", fake_post)
    client = OllamaClient(
        OllamaClientConfig(
            model="sakura-test",
            prompt_format="sakura",
            temperature=0.3,
            top_p=0.8,
        )
    )

    response = client.translate_batch(TranslationRequest(texts=["おはよう", "ありがとう"]))

    assert response.translations == ["早上好", "谢谢"]
    payload = captured["json"]
    assert payload["messages"][0]["content"].startswith("你是一个视觉小说翻译模型")  # type: ignore[index]
    assert "1. おはよう" not in payload["messages"][1]["content"]  # type: ignore[index]
    assert payload["options"] == {"temperature": 0.3, "num_predict": 360, "top_p": 0.8}  # type: ignore[index]


def test_ollama_sakura_format_rejects_internal_blank_line(monkeypatch) -> None:
    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"message": {"content": "早上好\n\n谢谢"}}

    monkeypatch.setattr("video_subtitle.infra.translation_clients.ensure_ollama_model", lambda *args: None)
    monkeypatch.setattr("video_subtitle.infra.translation_clients.httpx.post", lambda *args, **kwargs: FakeResponse())
    client = OllamaClient(OllamaClientConfig(model="sakura-test", prompt_format="sakura"))

    with pytest.raises(TranslationIntegrityError, match="数量不匹配"):
        client.translate_batch(TranslationRequest(texts=["おはよう", "ありがとう"]))


def test_ollama_think_switch_is_sent_at_top_level(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {"message": {"content": "1. 早上好"}}

    def fake_post(url, json=None, timeout=None):
        captured["json"] = json
        return FakeResponse()

    monkeypatch.setattr("video_subtitle.infra.translation_clients.ensure_ollama_model", lambda *args: None)
    monkeypatch.setattr("video_subtitle.infra.translation_clients.httpx.post", fake_post)
    client = OllamaClient(OllamaClientConfig(model="qwen-test", think=False))

    response = client.translate_batch(TranslationRequest(texts=["おはよう"]))

    assert response.translations == ["早上好"]
    assert captured["json"]["think"] is False  # type: ignore[index]
