from __future__ import annotations

import pytest

from video_subtitle.domain.models import SubtitleSegment
from video_subtitle.infra.models import TranslationResponse
from video_subtitle.infra.translation_clients import OllamaClient, OllamaClientConfig, SAKURA_SYSTEM_PROMPT
from video_subtitle.services.translation_service import TRANSLATION_STRATEGY_VERSION, TranslationService


class DummyCallbacks:
    def __init__(self) -> None:
        self.stopped = False
        self.paused = False
        self.completed = {}

    def on_stage(self, stage, detail="") -> None:
        pass

    def on_progress(self, overall, stage_pct, detail, extra=None) -> None:
        pass

    def on_error(self, message) -> None:
        pass

    def should_stop(self) -> bool:
        return self.stopped

    def should_pause(self) -> bool:
        return self.paused

    def on_batch_complete(self, result_map) -> None:
        self.completed.update(result_map)


def test_translation_strategy_version_invalidates_pre_integrity_cache() -> None:
    assert TRANSLATION_STRATEGY_VERSION == "film-v4-integrity-context"


def test_markdown_validator_allows_dialogue_dash(config_manager) -> None:
    service = TranslationService(config_manager)
    batch = [SubtitleSegment(1, 0, 1, "x")]
    raw = type("Raw", (), {"translations": ["- 没有什么."]})()
    assert service._validate_and_align(batch, raw) == {1: "- 没有什么."}


def test_markdown_validator_rejects_numbered_list(config_manager) -> None:
    service = TranslationService(config_manager)
    batch = [SubtitleSegment(1, 0, 1, "x")]
    raw = type("Raw", (), {"translations": ["1. 项目"]})()
    with pytest.raises(ValueError):
        service._validate_and_align(batch, raw)


def test_validator_allows_small_japanese_kana_residue(config_manager) -> None:
    service = TranslationService(config_manager)
    batch = [SubtitleSegment(1, 0, 1, "ゆうださん")]
    raw = type("Raw", (), {"translations": ["镜头那边的ゆうだ"]})()
    assert service._validate_and_align(batch, raw, source_lang="ja", target_language="zh") == {
        1: "镜头那边的ゆうだ"
    }


def test_validator_rejects_large_japanese_kana_residue(config_manager) -> None:
    service = TranslationService(config_manager)
    batch = [SubtitleSegment(1, 0, 1, "ゆうださん")]
    raw = type("Raw", (), {"translations": ["ゆうださんはまだここにいます"]})()
    with pytest.raises(ValueError, match="假名残留"):
        service._validate_and_align(batch, raw, source_lang="ja", target_language="zh")


def test_validator_rejects_three_contiguous_source_echoes_without_text_in_error(config_manager) -> None:
    service = TranslationService(config_manager)
    batch = [SubtitleSegment(index, 0, 1, f"原文 {index}!") for index in range(1, 4)]
    raw = type("Raw", (), {"translations": ["原文1", "原文 2。", "原文3"]})()

    with pytest.raises(ValueError, match="源文回显") as exc_info:
        service._validate_and_align(batch, raw, source_lang="ja", target_language="zh")
    assert "原文" not in str(exc_info.value)


@pytest.mark.parametrize("source", ["田中", "2024", "情報"])
def test_validator_allows_single_name_number_and_shared_hanzi_echo(config_manager, source: str) -> None:
    service = TranslationService(config_manager)
    batch = [SubtitleSegment(1, 0, 1, source)]
    raw = type("Raw", (), {"translations": [source]})()

    assert service._validate_and_align(batch, raw, source_lang="ja", target_language="zh") == {1: source}


def test_validator_rejects_clear_single_source_echo(config_manager) -> None:
    service = TranslationService(config_manager)
    source = "これは明らかな文章です"
    batch = [SubtitleSegment(1, 0, 1, source)]
    raw = type("Raw", (), {"translations": [source]})()

    with pytest.raises(ValueError, match="单条结果仍为源文"):
        service._validate_and_align(batch, raw, source_lang="ja", target_language="zh")


def test_validator_rejects_empty_translation_without_source_fallback(config_manager) -> None:
    service = TranslationService(config_manager)
    batch = [SubtitleSegment(1, 0, 1, "原文")]
    raw = type("Raw", (), {"translations": [""]})()

    with pytest.raises(ValueError, match="译文为空"):
        service._validate_and_align(batch, raw)


def test_client_model_namespace_includes_segment_signature(config_manager) -> None:
    service = TranslationService(config_manager)
    options = service._options()
    client = type("Client", (), {"clients": []})()

    first = service._client_model(client, options, [SubtitleSegment(1, 0, 1, "A")])
    second = service._client_model(client, options, [SubtitleSegment(1, 0, 1, "B")])

    assert first != second
    assert "segments=" in first


def test_client_model_identity_tracks_semantics_without_api_key(config_manager) -> None:
    service = TranslationService(config_manager)
    options = service._options()
    segment = [SubtitleSegment(1, 0, 1, "A")]

    class Config:
        model = "model-a"
        base_url = "https://example.test"
        system_prompt = "prompt-a"
        api_key = "secret-a"

    item = type("Client", (), {"name": "openai", "config": Config()})()
    client = type("Client", (), {"clients": [item]})()

    first = service._client_model(
        client, options, segment, source_lang="en", glossary={"A": "甲"}
    )
    item.config.api_key = "secret-b"
    same_without_key = service._client_model(
        client, options, segment, source_lang="en", glossary={"A": "甲"}
    )
    changed = service._client_model(
        client, options, segment, source_lang="en", target_language="zh-tw", glossary={"A": "甲"}
    )

    assert first == same_without_key
    assert first != changed
    assert "secret-a" not in first


def test_client_model_identity_uses_effective_sakura_prompt(config_manager) -> None:
    service = TranslationService(config_manager)
    client = type(
        "Client",
        (),
        {"clients": [OllamaClient(OllamaClientConfig(model="sakura", prompt_format="sakura"))]},
    )()

    identity = service._client_model(
        client,
        service._options(),
        [SubtitleSegment(1, 0, 1, "A")],
        source_lang="ja",
    )

    assert SAKURA_SYSTEM_PROMPT in identity


def test_client_model_identity_isolates_jav_content_prompt(config_manager) -> None:
    service = TranslationService(config_manager)
    client = type("Client", (), {"clients": []})()
    segments = [SubtitleSegment(1, 0, 1, "A")]
    general = service._client_model(client, service._options(), segments, source_lang="ja")

    config_manager.update({"content_profile": "jav"})
    jav = service._client_model(client, service._options(), segments, source_lang="ja")

    assert general != jav
    assert "JAV 成人内容翻译规则" in jav


def test_build_batches_can_keep_whole_file_when_char_limit_disabled(config_manager) -> None:
    service = TranslationService(config_manager)
    segments = [
        SubtitleSegment(index=i, start=0, end=1, text="长字幕" * 200)
        for i in range(1, 6)
    ]
    options = service._options()
    options.batch_size = 0
    options.max_batch_chars = 0

    assert service._build_batches(segments, options) == [segments]


def test_build_batches_split_scenes_at_configured_gap(config_manager) -> None:
    service = TranslationService(config_manager)
    segments = [
        SubtitleSegment(10, 0.0, 1.0, "a"),
        SubtitleSegment(20, 2.0, 3.0, "b"),
        SubtitleSegment(30, 32.999, 34.0, "c"),
        SubtitleSegment(40, 64.0, 65.0, "d"),
    ]
    options = service._options()
    options.batch_size = 0
    options.scene_gap_seconds = 30.0

    batches = service._build_batches(segments, options)

    assert [[item.index for item in batch] for batch in batches] == [[10, 20, 30], [40]]


def test_build_context_stays_in_scene_and_handles_nonsequential_ids(config_manager) -> None:
    service = TranslationService(config_manager)
    segments = [
        SubtitleSegment(10, 0.0, 1.0, "a"),
        SubtitleSegment(20, 2.0, 3.0, "b"),
        SubtitleSegment(30, 33.0, 34.0, "c"),
        SubtitleSegment(40, 35.0, 36.0, "d"),
    ]
    options = service._options()
    options.context_strategy = "partial"
    options.context_before = 3
    options.context_after = 3
    options.scene_gap_seconds = 30.0

    left = service._build_context([segments[1]], segments, options)
    right = service._build_context([segments[2]], segments, options)

    assert left == [{"id": 10, "text": "a"}]
    assert right == [{"id": 40, "text": "d"}]


def test_build_batches_uses_large_batches_without_char_limit(config_manager) -> None:
    service = TranslationService(config_manager)
    segments = [
        SubtitleSegment(index=i, start=0, end=1, text="长字幕" * 200)
        for i in range(1, 601)
    ]
    options = service._options()
    options.batch_size = 512
    options.max_batch_chars = 0

    batches = service._build_batches(segments, options)

    assert [len(batch) for batch in batches] == [512, 88]


def test_build_batches_respects_explicit_char_limit(config_manager) -> None:
    service = TranslationService(config_manager)
    segments = [
        SubtitleSegment(index=i, start=0, end=1, text="长字幕" * 200)
        for i in range(1, 6)
    ]
    options = service._options()
    options.batch_size = 0
    options.max_batch_chars = 1000

    batches = service._build_batches(segments, options)

    assert len(batches) > 1
    assert [segment.index for batch in batches for segment in batch] == [1, 2, 3, 4, 5]


def test_echoed_24_batch_bisects_to_12_and_commits_only_recovered_results(
    config_manager, tmp_path, monkeypatch
) -> None:
    service = TranslationService(config_manager)
    segments = [SubtitleSegment(index=i, start=0, end=1, text=f"日文台词{i}") for i in range(1, 25)]
    callbacks = DummyCallbacks()
    calls: list[tuple[int, bool]] = []

    class Client:
        clients = []
        provider = "test-provider"
        model = "test-model"

        def translate_batch(self, request, check_interrupt=None):
            calls.append((len(request.texts), bool(request.options.extra.get("integrity_retry"))))
            if len(request.texts) == 24:
                return TranslationResponse(request.texts, provider=self.provider, model=self.model)
            return TranslationResponse(
                [f"译文-{item_id}" for item_id in request.ids],
                provider=self.provider,
                model=self.model,
            )

    client = Client()
    monkeypatch.setattr(service, "_create_translation_client", lambda: client)
    committed: list[dict[int, str]] = []
    original_commit = service._commit_batch

    def record_commit(*args, **kwargs):
        committed.append(args[2])
        return original_commit(*args, **kwargs)

    monkeypatch.setattr(service, "_commit_batch", record_commit)
    result = service.translate(tmp_path / "input.srt", segments, "ja", None, callbacks)

    assert calls == [(24, False), (12, True), (12, True)]
    assert result == {segment.index: f"译文-{segment.index}" for segment in segments}
    assert committed == [result]


def test_single_severe_echo_fails_without_return_or_commit(config_manager) -> None:
    service = TranslationService(config_manager)
    callbacks = DummyCallbacks()
    source = "これは明らかな文章です"
    batch = [SubtitleSegment(1, 0, 1, source)]
    options = service._options()
    options.max_retries = 3

    class Client:
        provider = "test-provider"
        model = "test-model"

        def translate_batch(self, request, check_interrupt=None):
            return TranslationResponse([source], provider=self.provider, model=self.model)

    with pytest.raises(ValueError, match="完整性校验失败"):
        service._translate_batch_with_retry(
            Client(), batch, batch, None, options, callbacks, "ja", "zh"
        )
    assert callbacks.completed == {}


def test_one_clear_echo_inside_multi_item_batch_is_rejected(config_manager) -> None:
    service = TranslationService(config_manager)
    source = "これは明らかな日本語の文章です"
    batch = [
        SubtitleSegment(1, 0, 1, source),
        SubtitleSegment(2, 1, 2, "次の台詞です"),
    ]
    with pytest.raises(ValueError, match="明确源文回显"):
        service._validate_translation_integrity(
            batch,
            {1: source, 2: "这是下一句台词"},
            source_lang="ja",
            target_language="zh",
        )


def test_auto_source_language_still_rejects_severe_kana_output(config_manager) -> None:
    service = TranslationService(config_manager)
    batch = [SubtitleSegment(1, 0, 1, "broken source")]
    with pytest.raises(ValueError, match="日文假名残留"):
        service._validate_translation_integrity(
            batch,
            {1: "まったく別の日本語です"},
            source_lang="auto",
            target_language="zh",
        )


def test_invalid_checkpoint_translation_is_retranslated(config_manager, tmp_path, monkeypatch) -> None:
    service = TranslationService(config_manager)
    source = "これは明らかな日本語の文章です"
    segments = [SubtitleSegment(1, 0, 1, source)]
    callbacks = DummyCallbacks()

    class Client:
        clients = []
        provider = "test-provider"
        model = "test-model"

        def translate_batch(self, request, check_interrupt=None):
            return TranslationResponse(["这是明确的日语句子"], provider=self.provider, model=self.model)

    monkeypatch.setattr(service, "_create_translation_client", lambda: Client())
    monkeypatch.setattr(
        service.checkpoints,
        "load_record",
        lambda source_path, namespace="": ({1: source}, "test-provider", "test-model"),
    )
    monkeypatch.setattr(service.cache, "get_entry", lambda cache_key: None)

    result = service.translate(tmp_path / "input.srt", segments, "ja", None, callbacks)

    assert result == {1: "这是明确的日语句子"}


def test_integrity_split_retry_supplies_bounded_scene_context(config_manager) -> None:
    service = TranslationService(config_manager)
    callbacks = DummyCallbacks()
    segments = [
        SubtitleSegment(index=i, start=float(i), end=float(i) + 0.8, text=f"日文台词{i}")
        for i in range(1, 6)
    ]
    calls: list[tuple[list[str], list[dict] | None, bool]] = []

    class Client:
        provider = "test-provider"
        model = "test-model"

        def translate_batch(self, request, check_interrupt=None):
            retry = bool(request.options.extra.get("integrity_retry"))
            calls.append((list(request.ids), request.options.extra.get("context"), retry))
            translations = (
                [f"译文-{item_id}" for item_id in request.ids]
                if retry
                else list(request.texts)
            )
            return TranslationResponse(translations, provider=self.provider, model=self.model)

    result = service._translate_batch_with_retry(
        Client(), segments, segments, None, service._options(), callbacks, "ja", "zh"
    )

    assert result == {segment.index: f"译文-{segment.index}" for segment in segments}
    retry_calls = [item for item in calls if item[2]]
    assert retry_calls
    assert all(context for _, context, _ in retry_calls)
    first_target_ids = {int(item_id) for item_id in retry_calls[0][0]}
    first_context_ids = {item["id"] for item in retry_calls[0][1]}
    assert first_context_ids.isdisjoint(first_target_ids)
    assert first_context_ids


def test_translation_records_actual_provider_and_rejects_mixed_fallbacks(config_manager) -> None:
    service = TranslationService(config_manager)
    batch = [SubtitleSegment(1, 0, 1, "source")]
    callbacks = DummyCallbacks()

    class Client:
        provider = "local_ct2"
        model = "nllb"

        def translate_batch(self, request, check_interrupt=None):
            return TranslationResponse(["translated"], provider=self.provider, model=self.model)

    client = Client()
    result = service._translate_batch_with_retry(
        client,
        batch,
        batch,
        None,
        service._options(),
        callbacks,
        "ja",
        "zh",
    )

    assert result == {1: "translated"}
    assert service.last_provider == "local_ct2"
    assert service.last_model == "nllb"
    assert service.selected_model == "nllb"

    client.provider = "openai-completions"
    client.model = "deepseek"
    with pytest.raises(RuntimeError, match="翻译 provider 在同一任务中发生切换"):
        service._translate_batch_with_retry(
            client,
            batch,
            batch,
            None,
            service._options(),
            callbacks,
            "ja",
            "zh",
        )


def test_cached_actual_model_identity_is_enforced(config_manager) -> None:
    service = TranslationService(config_manager)

    service._adopt_provider_identity("openai-compatible", "deepseek-v4-flash-a")
    service._adopt_provider_identity("openai-compatible", "deepseek-v4-flash-a")

    with pytest.raises(RuntimeError, match="翻译 provider 在同一任务中发生切换"):
        service._adopt_provider_identity("openai-compatible", "deepseek-v4-flash-b")
