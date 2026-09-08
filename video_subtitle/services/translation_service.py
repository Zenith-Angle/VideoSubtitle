from __future__ import annotations

import os
import concurrent.futures
import hashlib
import json
import re
import threading
import time
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path

from video_subtitle.config.manager import ConfigManager
from video_subtitle.config.content_profiles import translation_instructions
from video_subtitle.domain.interfaces import TaskCallbacks
from video_subtitle.domain.models import SubtitleSegment
from video_subtitle.infra.errors import TranslationInterrupted
from video_subtitle.infra.models import TranslationOptions as InfraTranslationOptions
from video_subtitle.infra.models import TranslationRequest
from video_subtitle.infra.translation_clients import (
    FallbackTranslationClient,
    GoogleTranslateClient,
    GoogleTranslateConfig,
    LocalCTranslate2Client,
    LocalCTranslate2Config,
    MicrosoftTranslateClient,
    MicrosoftTranslateConfig,
    MyMemoryClient,
    MyMemoryConfig,
    OllamaClient,
    OllamaClientConfig,
    OpenAICompatibleClient,
    OpenAICompatibleConfig,
)
from video_subtitle.services.cache_service import (
    CheckpointStore,
    TranslationCache,
    canonical_translation_identity,
    identity_namespace,
)


TRANSLATION_STRATEGY_VERSION = "film-v4-integrity-context"


class MixedTranslationProviderError(RuntimeError):
    """A task must not silently combine outputs from different providers."""


class TranslationIntegrityError(ValueError):
    """The provider returned a structurally valid but unusable translation."""


@dataclass(slots=True)
class TranslationOptions:
    batch_size: int
    concurrency: int
    max_retries: int
    context_before: int
    context_after: int
    context_strategy: str
    max_batch_chars: int = 0  # 0 表示不按字符数拆分，优先让大上下文模型处理整片/大批次
    scene_gap_seconds: float = 30.0


class TranslationService:
    def __init__(self, config: ConfigManager):
        self.config = config
        self.cache = TranslationCache(config.cache_dir())
        self.checkpoints = CheckpointStore(config.cache_dir())
        self.selected_model: str | None = None
        self.last_provider: str | None = None
        self.last_model: str | None = None
        self._provider_lock = threading.Lock()

    def translate(
        self,
        source_path: Path,
        segments: list[SubtitleSegment],
        source_lang: str,
        glossary: dict[str, str] | None,
        callbacks: TaskCallbacks,
    ) -> dict[int, str]:
        self.last_provider = None
        self.last_model = None
        self.selected_model = None
        options = self._options()
        client = self._create_translation_client()
        target_language = self._target_language()
        client_model = self._client_model(
            client,
            options,
            segments,
            source_lang=source_lang,
            target_language=target_language,
            glossary=glossary,
        )
        translations, checkpoint_provider, checkpoint_model = self.checkpoints.load_record(
            source_path, namespace=client_model
        )
        checkpoint_has_identity = bool(checkpoint_provider and checkpoint_model)
        if translations and not checkpoint_has_identity:
            # Legacy checkpoints cannot prove which concrete remote model produced them.
            translations = {}
        total = len(segments)
        valid_ids = {segment.index for segment in segments}
        segments_by_id = {segment.index: segment for segment in segments}
        # checkpoint/cache 可能来自旧版本或不同 ASR 切分；进入本轮任务前必须只保留当前字幕 ID。
        translations = {key: value for key, value in translations.items() if key in valid_ids}
        validated_checkpoint: dict[int, str] = {}
        for segment_id, text in translations.items():
            try:
                self._validate_translation_integrity(
                    [segments_by_id[segment_id]],
                    {segment_id: text},
                    source_lang=source_lang,
                    target_language=target_language,
                )
            except (TypeError, ValueError):
                continue
            validated_checkpoint[segment_id] = text
        translations = validated_checkpoint
        if translations and checkpoint_has_identity:
            self._adopt_provider_identity(str(checkpoint_provider), str(checkpoint_model))

        for segment in segments:
            if segment.index in translations:
                continue
            cache_key = self.cache.key(
                segment.text,
                source_lang,
                target_language,
                glossary,
                client_model,
            )
            cached = self.cache.get_entry(cache_key)
            if cached and cached["actual_provider"] and cached["actual_model"]:
                try:
                    self._validate_translation_integrity(
                        [segment],
                        {segment.index: cached["translation"]},
                        source_lang=source_lang,
                        target_language=target_language,
                    )
                except (TypeError, ValueError):
                    continue
                self._adopt_provider_identity(
                    cached["actual_provider"], cached["actual_model"]
                )
                translations[segment.index] = cached["translation"]

        missing = [segment for segment in segments if segment.index not in translations]
        if not missing:
            callbacks.on_progress(90, 100, "译文已从缓存或 checkpoint 恢复", {"translated_count": total})
            return translations

        batches = self._build_batches(missing, options)
        max_workers = max(1, options.concurrency)
        if any(item.name in {"local_ct2", "ollama", "mymemory"} for item in client.clients):
            max_workers = 1

        # 本地 provider 串行更稳，云端 provider 才允许并发。
        if max_workers == 1:
            for batch in batches:
                self._pause_gate(callbacks)
                result = self._translate_batch_with_retry(
                    client, batch, segments, glossary, options, callbacks, source_lang, target_language
                )
                self._commit_batch(
                    source_path,
                    translations,
                    result,
                    batch,
                    source_lang,
                    glossary,
                    client_model,
                    callbacks,
                    total,
                    target_language=target_language,
                )
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_map = {
                    executor.submit(
                        self._translate_batch_with_retry,
                        client,
                        batch,
                        segments,
                        glossary,
                        options,
                        callbacks,
                        source_lang,
                        target_language,
                    ): batch
                    for batch in batches
                }
                for future in concurrent.futures.as_completed(future_map):
                    self._pause_gate(callbacks)
                    result = future.result()
                    self._commit_batch(
                        source_path,
                        translations,
                        result,
                        future_map[future],
                        source_lang,
                        glossary,
                        client_model,
                        callbacks,
                        total,
                        target_language=target_language,
                    )

        missing_ids = [segment.index for segment in segments if segment.index not in translations]
        if missing_ids:
            raise RuntimeError(f"翻译结果缺失字幕 ID: {missing_ids[:10]}")
        return translations

    def selected_profile_model(self) -> str | None:
        """Return the configured task-selected profile model, not a fallback winner."""

        cfg = self.config.get()
        llm = cfg.get("llm", {}) or {}
        profiles = llm.get("profiles", {}) or {}
        translation = cfg.get("translation", {}) or {}
        profile_name = translation.get("translation_profile") or translation.get("primary_profile")
        chain = list(llm.get("fallback_chain", []) or [])
        candidates = [profile_name, *chain]
        for name in candidates:
            if not name:
                continue
            profile = profiles.get(name, {}) or {}
            model = profile.get("model_id") or profile.get("model") or name
            if model:
                return str(model)
        return None

    def _target_language(self) -> str:
        """读取任务级目标语言，未配置时保持现有简体中文默认值。"""

        return str(self.config.get().get("translation", {}).get("target_language", "zh") or "zh")

    def _options(self) -> TranslationOptions:
        cfg = self.config.get().get("translation", {})
        return TranslationOptions(
            batch_size=int(cfg.get("batch_size", 96)),
            concurrency=int(cfg.get("concurrency", 1)),
            max_retries=int(cfg.get("max_retries", 3)),
            context_before=int(cfg.get("context_before", 2)),
            context_after=int(cfg.get("context_after", 1)),
            context_strategy=str(cfg.get("context_strategy", "partial")),
            max_batch_chars=int(cfg.get("max_batch_chars", 0)),
            scene_gap_seconds=float(cfg.get("scene_gap_seconds", 30.0)),
        )

    def _pause_gate(self, callbacks: TaskCallbacks) -> None:
        if callbacks.should_stop():
            raise TranslationInterrupted("任务已取消")
        while callbacks.should_pause():
            callbacks.on_progress(0, 0, "任务已暂停，等待恢复")
            time.sleep(0.25)
            if callbacks.should_stop():
                raise TranslationInterrupted("任务已取消")

    def _build_batches(
        self,
        segments: list[SubtitleSegment],
        options: TranslationOptions,
    ) -> list[list[SubtitleSegment]]:
        """按 segment 数量和总字符数双重限制构建批次。

        DeepSeek 等大上下文 provider 默认允许整片或大批次请求；只有显式设置
        max_batch_chars > 0 时，才继续按字符数拆分，避免小模型上下文溢出。
        """
        scenes: list[list[SubtitleSegment]] = []
        for segment in segments:
            if (
                scenes
                and options.scene_gap_seconds > 0
                and segment.start - scenes[-1][-1].end >= options.scene_gap_seconds
            ):
                scenes.append([])
            if not scenes:
                scenes.append([])
            scenes[-1].append(segment)
        rough: list[list[SubtitleSegment]] = []
        for scene in scenes:
            size = len(scene) if options.batch_size <= 0 else max(1, options.batch_size)
            rough.extend(scene[i : i + size] for i in range(0, len(scene), size))
        if options.max_batch_chars <= 0:
            return [batch for batch in rough if batch]

        def split_chars(batch: list[SubtitleSegment]) -> list[list[SubtitleSegment]]:
            if len(batch) <= 1 or sum(len(segment.text) for segment in batch) <= options.max_batch_chars:
                return [batch]
            mid = len(batch) // 2
            return [*split_chars(batch[:mid]), *split_chars(batch[mid:])]

        refined: list[list[SubtitleSegment]] = []
        for batch in rough:
            refined.extend(split_chars(batch))
        return refined

    def _translate_batch_with_retry(
        self,
        client: FallbackTranslationClient,
        batch: list[SubtitleSegment],
        all_segments: list[SubtitleSegment],
        glossary: dict[str, str] | None,
        options: TranslationOptions,
        callbacks: TaskCallbacks,
        source_lang: str,
        target_language: str = "zh",
        *,
        integrity_retry: bool = False,
        integrity_depth: int = 0,
    ) -> dict[int, str]:
        self._pause_gate(callbacks)
        if not batch:
            return {}
        try:
            context_options = options
            if integrity_retry:
                context_options = replace(
                    options,
                    context_strategy="partial",
                    context_before=max(4, options.context_before),
                    context_after=max(4, options.context_after),
                )
            raw = client.translate_batch(
                TranslationRequest(
                    texts=[segment.text for segment in batch],
                    ids=[str(segment.index) for segment in batch],
                    options=InfraTranslationOptions(
                        source_language=source_lang,
                        target_language=target_language,
                        timeout_seconds=float(self.config.get().get("llm", {}).get("timeout", 60)),
                        batch_size=options.batch_size,
                        extra={
                            "context": self._build_context(batch, all_segments, context_options),
                            "target_ids": [segment.index for segment in batch],
                            "glossary": glossary or {},
                            "style": self.config.get().get("translation", {}).get("style", "natural_subtitle"),
                            "max_context_chars": 6000 if context_options.context_strategy != "off" else 0,
                            "integrity_retry": integrity_retry,
                            "content_instructions": translation_instructions(
                                self.config.get().get("content_profile")
                            ),
                        },
                    ),
                ),
                check_interrupt=lambda: self._raise_if_interrupted(callbacks),
            )
            aligned = self._validate_and_align(
                batch,
                raw,
                source_lang=source_lang,
                target_language=target_language,
            )
            self._record_actual_provider(raw)
            return aligned
        except MixedTranslationProviderError:
            raise
        except TranslationIntegrityError:
            max_integrity_depth = int(
                self.config.get().get("translation", {}).get("integrity_max_split_depth", 5)
            )
            if len(batch) == 1 or integrity_depth >= max_integrity_depth:
                raise
            midpoint = len(batch) // 2
            left = self._translate_batch_with_retry(
                client,
                batch[:midpoint],
                all_segments,
                glossary,
                options,
                callbacks,
                source_lang,
                target_language,
                integrity_retry=True,
                integrity_depth=integrity_depth + 1,
            )
            right = self._translate_batch_with_retry(
                client,
                batch[midpoint:],
                all_segments,
                glossary,
                options,
                callbacks,
                source_lang,
                target_language,
                integrity_retry=True,
                integrity_depth=integrity_depth + 1,
            )
            return {**left, **right}
        except Exception:
            if options.max_retries <= 0 or len(batch) == 1:
                raise
            child_options = TranslationOptions(
                batch_size=options.batch_size,
                concurrency=options.concurrency,
                max_retries=options.max_retries - 1,
                context_before=options.context_before,
                context_after=options.context_after,
                context_strategy=options.context_strategy,
                max_batch_chars=options.max_batch_chars,
                scene_gap_seconds=options.scene_gap_seconds,
            )
            midpoint = len(batch) // 2
            left = self._translate_batch_with_retry(
                client,
                batch[:midpoint],
                all_segments,
                glossary,
                child_options,
                callbacks,
                source_lang,
                target_language,
                integrity_retry=integrity_retry,
                integrity_depth=integrity_depth,
            )
            right = self._translate_batch_with_retry(
                client,
                batch[midpoint:],
                all_segments,
                glossary,
                child_options,
                callbacks,
                source_lang,
                target_language,
                integrity_retry=integrity_retry,
                integrity_depth=integrity_depth,
            )
            return {**left, **right}

    def _build_context(
        self,
        batch: list[SubtitleSegment],
        all_segments: list[SubtitleSegment],
        options: TranslationOptions,
    ) -> list[dict] | None:
        if options.context_strategy == "off":
            return None
        positions = {segment.index: position for position, segment in enumerate(all_segments)}
        try:
            batch_positions = sorted(positions[segment.index] for segment in batch)
        except KeyError as exc:
            raise ValueError("翻译批次不属于当前字幕集合") from exc
        first_position = batch_positions[0]
        last_position = batch_positions[-1]
        scene_first = first_position
        while scene_first > 0:
            gap = all_segments[scene_first].start - all_segments[scene_first - 1].end
            if options.scene_gap_seconds > 0 and gap >= options.scene_gap_seconds:
                break
            scene_first -= 1
        scene_last = last_position + 1
        while scene_last < len(all_segments):
            gap = all_segments[scene_last].start - all_segments[scene_last - 1].end
            if options.scene_gap_seconds > 0 and gap >= options.scene_gap_seconds:
                break
            scene_last += 1
        first = max(scene_first, first_position - options.context_before)
        last = min(scene_last, last_position + 1 + options.context_after)
        batch_ids = {segment.index for segment in batch}
        return [
            {"id": segment.index, "text": segment.text}
            for segment in all_segments[first:last]
            if segment.index not in batch_ids
        ]

    def _validate_and_align(
        self,
        batch: list[SubtitleSegment],
        raw,
        source_lang: str = "auto",
        target_language: str = "zh",
    ) -> dict[int, str]:
        raw_items = getattr(raw, "translations", None)
        if raw_items is None or isinstance(raw_items, (str, bytes, bytearray)):
            raise ValueError("翻译结果结构无效")
        try:
            items = list(raw_items)
        except TypeError as exc:
            raise ValueError("翻译结果结构无效") from exc
        if len(items) != len(batch):
            raise ValueError(f"翻译条数不一致: 期望 {len(batch)}，实际 {len(items)}")
        result: dict[int, str] = {}
        for segment, item in zip(batch, items):
            expected_id = segment.index
            if not isinstance(item, str):
                raise ValueError(f"字幕 {expected_id} 译文类型无效")
            text = item.strip()
            if not text:
                raise ValueError(f"字幕 {expected_id} 译文为空")
            # Markdown 列表常是模型格式污染；但字幕对白允许前导 '- '。
            if re.search(r"(?m)^\s*(?:[*+]\s+|\d+\.\s+)", text):
                raise ValueError(f"字幕 {expected_id} 疑似返回 Markdown 列表")
            if "-->" in text:
                raise ValueError(f"字幕 {expected_id} 返回了 SRT 时间轴")
            result[expected_id] = text
        self._validate_translation_integrity(
            batch,
            result,
            source_lang=source_lang,
            target_language=target_language,
        )
        return result

    @staticmethod
    def _normalize_integrity_text(text: str) -> str:
        """Normalize text for conservative source-echo comparison."""

        normalized = unicodedata.normalize("NFKC", text).casefold()
        return "".join(
            char
            for char in normalized
            if not char.isspace() and not unicodedata.category(char).startswith("P")
        )

    @classmethod
    def _is_source_echo(cls, source: str, translation: str) -> bool:
        normalized_source = cls._normalize_integrity_text(source)
        return bool(normalized_source) and normalized_source == cls._normalize_integrity_text(translation)

    @staticmethod
    def _is_japanese_to_chinese(source_lang: str, target_language: str) -> bool:
        source = str(source_lang or "").strip().lower().replace("_", "-")
        target = str(target_language or "").strip().lower().replace("_", "-")
        return source in {"ja", "ja-jp", "jp", "jpn", "japanese"} and target.startswith("zh")

    @staticmethod
    def _has_severe_kana_residue(text: str) -> bool:
        normalized = unicodedata.normalize("NFKC", text)
        meaningful = [
            char
            for char in normalized
            if not char.isspace() and not unicodedata.category(char).startswith("P")
        ]
        if not meaningful:
            return False
        kana_count = sum(
            0x3040 <= ord(char) <= 0x30FF or 0xFF66 <= ord(char) <= 0xFF9F
            for char in meaningful
        )
        # A short kana name can be a legitimate untranslated proper noun. Require
        # several kana and a clear majority before treating it as residual source.
        return kana_count >= 4 and kana_count / len(meaningful) >= 0.6

    @classmethod
    def _is_clear_single_source_echo(
        cls,
        source: str,
        *,
        source_lang: str,
        target_language: str,
    ) -> bool:
        normalized = cls._normalize_integrity_text(source)
        if len(normalized) < 6:
            return False
        if all(char.isdigit() or 0x3400 <= ord(char) <= 0x9FFF for char in normalized):
            return False
        if cls._is_japanese_to_chinese(source_lang, target_language):
            kana_count = sum(
                0x3040 <= ord(char) <= 0x30FF or 0xFF66 <= ord(char) <= 0xFF9F
                for char in normalized
            )
            if normalized.endswith("さん") and len(normalized) <= 6:
                return False
            return len(normalized) >= 5 and kana_count >= 4
        # A multi-word, non-CJK source line is unlikely to be a legitimate
        # target-language proper noun. Keep shorter names and identifiers allowed.
        return len(normalized) >= 12 and any(char.isalpha() for char in normalized)

    def _validate_translation_integrity(
        self,
        batch: list[SubtitleSegment],
        result: dict[int, str],
        *,
        source_lang: str,
        target_language: str,
    ) -> None:
        echo_flags = [self._is_source_echo(segment.text, result[segment.index]) for segment in batch]
        echo_count = sum(echo_flags)
        clear_echo_flags = [
            is_echo
            and self._is_clear_single_source_echo(
                segment.text,
                source_lang=source_lang,
                target_language=target_language,
            )
            for segment, is_echo in zip(batch, echo_flags)
        ]
        if any(clear_echo_flags):
            raise TranslationIntegrityError(
                "翻译完整性校验失败：单条结果仍为源文"
                if len(batch) == 1
                else "翻译完整性校验失败：检测到明确源文回显"
            )
        if echo_count >= 3 and echo_count * 2 >= len(batch):
            raise TranslationIntegrityError(
                "翻译完整性校验失败：批次中源文回显比例过高"
            )
        run_length = 0
        for is_echo in echo_flags:
            run_length = run_length + 1 if is_echo else 0
            if run_length >= 3:
                raise TranslationIntegrityError(
                    "翻译完整性校验失败：检测到连续源文回显"
                )

        if str(target_language or "").strip().lower().replace("_", "-").startswith("zh"):
            kana_flags = [
                self._has_severe_kana_residue(result[segment.index])
                for segment in batch
            ]
            if any(kana_flags):
                raise TranslationIntegrityError(
                    "翻译完整性校验失败：检测到日文假名残留"
                )

    def _adopt_provider_identity(self, provider: str, model: str) -> None:
        provider = str(provider or "unknown")
        model = str(model or provider)
        with self._provider_lock:
            if self.last_provider is not None and (provider, model) != (self.last_provider, self.last_model):
                raise MixedTranslationProviderError(
                    "翻译 provider 在同一任务中发生切换："
                    f"{self.last_provider}/{self.last_model} -> {provider}/{model}"
                )
            self.last_provider = provider
            self.last_model = model
            self.selected_model = model

    def _record_actual_provider(self, response) -> None:
        provider = str(getattr(response, "provider", "") or "unknown")
        model = str(getattr(response, "model", "") or provider)
        self._adopt_provider_identity(provider, model)

    def _raise_if_interrupted(self, callbacks: TaskCallbacks) -> None:
        if callbacks.should_stop():
            raise TranslationInterrupted("任务已取消")
        if callbacks.should_pause():
            raise TranslationInterrupted("任务已暂停")

    def _client_model(
        self,
        client: FallbackTranslationClient,
        options: TranslationOptions,
        segments: list[SubtitleSegment],
        *,
        source_lang: str = "auto",
        target_language: str = "zh",
        glossary: dict[str, str] | None = None,
    ) -> str:
        provider_chain: list[dict[str, object]] = []
        prompts: list[str] = []
        endpoints: list[str] = []
        models: list[str] = []
        for item in client.clients:
            cfg = getattr(item, "config", None)
            descriptor: dict[str, object] = {"provider": item.name}
            for attr in (
                "model",
                "model_name",
                "base_url",
                "endpoint",
                "tokenizer_name",
                "device",
                "compute_type",
                "thinking",
                "reasoning_effort",
                "prompt_format",
                "temperature",
                "top_p",
                "think",
            ):
                value = getattr(cfg, attr, None)
                if value not in (None, ""):
                    descriptor[attr] = value
            system_prompt = str(
                getattr(item, "effective_system_prompt", None)
                or getattr(cfg, "system_prompt", "")
                or ""
            )
            if system_prompt:
                descriptor["system_prompt"] = system_prompt
                prompts.append(system_prompt)
            endpoint = str(getattr(cfg, "endpoint", None) or getattr(cfg, "base_url", None) or "")
            if endpoint:
                endpoints.append(endpoint)
            model_name = str(getattr(cfg, "model", None) or getattr(cfg, "model_name", None) or item.name)
            models.append(model_name)
            provider_chain.append(descriptor)
        signature = self._segment_signature(segments)
        style = str(self.config.get().get("translation", {}).get("style", "natural_subtitle"))
        content_prompt = translation_instructions(self.config.get().get("content_profile"))
        if content_prompt:
            prompts.append(content_prompt)
        strategy = (
            f"{TRANSLATION_STRATEGY_VERSION}|batch={options.batch_size}|"
            f"chars={options.max_batch_chars}|ctx={options.context_strategy}:"
            f"{options.context_before}:{options.context_after}:gap={options.scene_gap_seconds:g}"
        )
        identity = canonical_translation_identity(
            source_signature=signature,
            source_lang=source_lang,
            target_lang=target_language,
            glossary=glossary,
            prompt=json.dumps(prompts, ensure_ascii=False, separators=(",", ":")),
            style=style,
            provider_chain=provider_chain,
            endpoint=json.dumps(endpoints, ensure_ascii=False, separators=(",", ":")),
            model=json.dumps(models, ensure_ascii=False, separators=(",", ":")),
            strategy=strategy,
        )
        # 保留 segments= 可读标记，便于旧诊断工具识别；真正的 namespace 是规范 JSON 身份。
        return f"{TRANSLATION_STRATEGY_VERSION}|segments={signature}|identity={identity_namespace(identity)}"

    def _segment_signature(self, segments: list[SubtitleSegment]) -> str:
        """把 checkpoint 绑定到本次 ASR 切分，避免不同模型共用同一视频路径时串档。"""

        payload = [
            {
                "index": segment.index,
                "start": round(segment.start, 3),
                "end": round(segment.end, 3),
                "text": segment.text,
            }
            for segment in segments
        ]
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def _create_translation_client(self) -> FallbackTranslationClient:
        cfg = self.config.get()
        profiles = cfg.get("llm", {}).get("profiles", {})
        chain = cfg.get("llm", {}).get("fallback_chain", [])
        clients = []
        self.selected_model = self.selected_profile_model()
        for name in chain:
            profile = profiles.get(name)
            if not profile:
                continue
            provider = profile.get("provider") or profile.get("api")
            model_id = profile.get("model_id") or ""
            if provider == "local_ct2":
                clients.append(
                    LocalCTranslate2Client(
                        self.config.model_dir(),
                        LocalCTranslate2Config(
                            model_name=model_id or "nllb-200-distilled-600m-ct2"
                        ),
                    )
                )
            elif provider == "ollama":
                clients.append(
                    OllamaClient(
                        OllamaClientConfig(
                            model=model_id or "qwen3:4b",
                            base_url=profile.get("base_url") or "http://127.0.0.1:11434",
                            system_prompt=profile.get("system_prompt") or OllamaClientConfig.system_prompt,
                            prompt_format=profile.get("prompt_format") or "numbered",
                            temperature=float(profile["temperature"]) if profile.get("temperature") is not None else 0.2,
                            top_p=float(profile["top_p"]) if profile.get("top_p") is not None else None,
                            think=profile.get("think") if isinstance(profile.get("think"), bool) else None,
                        )
                    )
                )
            elif provider in {"openai_compatible", "openai-completions"}:
                api_key_env = str(profile.get("api_key_env") or "").strip()
                api_key = os.environ.get(api_key_env, "") if api_key_env else str(profile.get("api_key") or "")
                clients.append(
                    OpenAICompatibleClient(
                        OpenAICompatibleConfig(
                            base_url=profile.get("base_url") or "",
                            api_key=api_key,
                            model=model_id,
                            system_prompt=profile.get("system_prompt") or OpenAICompatibleConfig.system_prompt,
                            thinking=profile.get("thinking") or "",
                            reasoning_effort=profile.get("reasoning_effort") or "",
                            auth_mode=profile.get("auth_mode") or "bearer",
                            allow_insecure_http=bool(profile.get("allow_insecure_http", False)),
                            timeout=float(profile.get("timeout") or 180),
                            request_retries=int(profile.get("request_retries", 2)),
                        )
                    )
                )
            elif provider == "google":
                clients.append(
                    GoogleTranslateClient(
                        GoogleTranslateConfig(
                            api_key=profile.get("api_key") or "",
                            endpoint=profile.get("endpoint") or GoogleTranslateConfig.endpoint,
                        )
                    )
                )
            elif provider == "microsoft":
                clients.append(
                    MicrosoftTranslateClient(
                        MicrosoftTranslateConfig(
                            api_key=profile.get("api_key") or "",
                            region=profile.get("region") or "",
                            endpoint=profile.get("endpoint") or MicrosoftTranslateConfig.endpoint,
                        )
                    )
                )
            elif provider in {"mymemory", "mymemory_public"}:
                clients.append(
                    MyMemoryClient(
                        MyMemoryConfig(
                            endpoint=profile.get("endpoint") or MyMemoryConfig.endpoint,
                            email=profile.get("email"),
                        )
                    )
                )
        if not clients:
            raise RuntimeError("没有可用的翻译 provider，请检查 fallback_chain 和 profiles。")
        return FallbackTranslationClient(clients)

    def _commit_batch(
        self,
        source_path: Path,
        translations: dict[int, str],
        result: dict[int, str],
        batch: list[SubtitleSegment],
        source_lang: str,
        glossary: dict[str, str] | None,
        model: str,
        callbacks: TaskCallbacks,
        total: int,
        target_language: str = "zh",
    ) -> None:
        translations.update(result)
        for segment in batch:
            zh = result.get(segment.index)
            if not zh:
                continue
            cache_key = self.cache.key(segment.text, source_lang, target_language, glossary, model)
            self.cache.set(
                cache_key,
                segment.text,
                zh,
                source_lang,
                target_language,
                model,
                actual_provider=self.last_provider or "",
                actual_model=self.last_model or "",
            )
        self.checkpoints.save(
            source_path,
            translations,
            namespace=model,
            actual_provider=self.last_provider or "",
            actual_model=self.last_model or "",
        )
        callbacks.on_batch_complete(result)
        callbacks.on_progress(
            80,
            int(len(translations) / total * 100),
            f"已翻译 {len(translations)}/{total}",
            {"translated_count": len(translations), "total_segments": total},
        )
