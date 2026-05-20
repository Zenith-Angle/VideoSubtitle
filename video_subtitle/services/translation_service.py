from __future__ import annotations

import concurrent.futures
import hashlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

from video_subtitle.config.manager import ConfigManager
from video_subtitle.domain.interfaces import TaskCallbacks
from video_subtitle.domain.models import SubtitleSegment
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
from video_subtitle.services.cache_service import CheckpointStore, TranslationCache


TRANSLATION_STRATEGY_VERSION = "film-v2-batch512"
KANA_RE = re.compile(r"[\u3040-\u30ff]")
HAN_RE = re.compile(r"[\u3400-\u9fff]")


class TranslationInterrupted(RuntimeError):
    pass


@dataclass(slots=True)
class TranslationOptions:
    batch_size: int
    concurrency: int
    max_retries: int
    context_before: int
    context_after: int
    context_strategy: str
    max_batch_chars: int = 0  # 0 表示不按字符数拆分，优先让大上下文模型处理整片/大批次


class TranslationService:
    def __init__(self, config: ConfigManager):
        self.config = config
        self.cache = TranslationCache(config.cache_dir())
        self.checkpoints = CheckpointStore(config.cache_dir())

    def translate(
        self,
        source_path: Path,
        segments: list[SubtitleSegment],
        source_lang: str,
        glossary: dict[str, str] | None,
        callbacks: TaskCallbacks,
    ) -> dict[int, str]:
        options = self._options()
        client = self._create_translation_client()
        client_model = self._client_model(client, options, segments)
        translations = self.checkpoints.load(source_path, namespace=client_model)
        total = len(segments)
        valid_ids = {segment.index for segment in segments}
        # checkpoint/cache 可能来自旧版本或不同 ASR 切分；进入本轮任务前必须只保留当前字幕 ID。
        translations = {key: value for key, value in translations.items() if key in valid_ids}

        for segment in segments:
            if segment.index in translations:
                continue
            cache_key = self.cache.key(
                segment.text,
                source_lang,
                "zh",
                glossary,
                client_model,
            )
            cached = self.cache.get(cache_key)
            if cached:
                translations[segment.index] = cached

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
                    client, batch, segments, glossary, options, callbacks, source_lang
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
                    )

        missing_ids = [segment.index for segment in segments if segment.index not in translations]
        if missing_ids:
            raise RuntimeError(f"翻译结果缺失字幕 ID: {missing_ids[:10]}")
        translations = self._repair_kana_residue(
            source_path,
            translations,
            segments,
            source_lang,
            glossary,
            options,
            client,
            client_model,
            callbacks,
        )
        return translations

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
        if options.batch_size <= 0:
            rough = [segments]
        else:
            rough = [
                segments[i : i + options.batch_size]
                for i in range(0, len(segments), options.batch_size)
            ]
        if options.max_batch_chars <= 0:
            return [batch for batch in rough if batch]
        refined: list[list[SubtitleSegment]] = []
        for batch in rough:
            if len(batch) <= 1:
                refined.append(batch)
                continue
            total_chars = sum(len(segment.text) for segment in batch)
            if total_chars <= options.max_batch_chars:
                refined.append(batch)
            else:
                mid = len(batch) // 2
                refined.extend(self._build_batches(batch[:mid], options))
                refined.extend(self._build_batches(batch[mid:], options))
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
    ) -> dict[int, str]:
        self._pause_gate(callbacks)
        if not batch:
            return {}
        try:
            raw = client.translate_batch(
                TranslationRequest(
                    texts=[segment.text for segment in batch],
                    ids=[str(segment.index) for segment in batch],
                    options=InfraTranslationOptions(
                        source_language=source_lang,
                        target_language="zh",
                        timeout_seconds=float(self.config.get().get("llm", {}).get("timeout", 60)),
                        batch_size=options.batch_size,
                        extra={
                            "context": self._build_context(batch, all_segments, options),
                            "glossary": glossary or {},
                            "style": self.config.get().get("translation", {}).get("style", "natural_subtitle"),
                            "max_context_chars": 6000 if options.context_strategy != "off" else 0,
                        },
                    ),
                ),
                check_interrupt=lambda: self._raise_if_interrupted(callbacks),
            )
            return self._validate_and_align(batch, raw)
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
            )
            midpoint = len(batch) // 2
            left = self._translate_batch_with_retry(
                client, batch[:midpoint], all_segments, glossary, child_options, callbacks, source_lang
            )
            right = self._translate_batch_with_retry(
                client, batch[midpoint:], all_segments, glossary, child_options, callbacks, source_lang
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
        first = max(0, batch[0].index - 1 - options.context_before)
        last = min(len(all_segments), batch[-1].index + options.context_after)
        return [
            {"id": segment.index, "text": segment.text}
            for segment in all_segments[first:last]
        ]

    def _validate_and_align(
        self,
        batch: list[SubtitleSegment],
        raw,
    ) -> dict[int, str]:
        items = list(raw.translations)
        if len(items) != len(batch):
            raise ValueError(f"翻译条数不一致: 期望 {len(batch)}，实际 {len(items)}")
        result: dict[int, str] = {}
        for segment, item in zip(batch, items):
            expected_id = segment.index
            text = str(item or "").strip()
            if not text:
                # 在线模型偶发单条空译文时，不让整片任务失败；回填原文并在最终残留假名统计中暴露风险。
                text = segment.text.strip() or "[空译文]"
            # Markdown 列表常是模型格式污染；但字幕对白允许前导 '- '。
            if re.search(r"(?m)^\s*(?:[*+]\s+|\d+\.\s+)", text):
                raise ValueError(f"字幕 {expected_id} 疑似返回 Markdown 列表")
            if "-->" in text:
                raise ValueError(f"字幕 {expected_id} 返回了 SRT 时间轴")
            result[expected_id] = text
        return result

    def _kana_residue_limit(self, total: int) -> int:
        return max(10, (total + 19) // 20)

    def _repair_kana_residue(
        self,
        source_path: Path,
        translations: dict[int, str],
        segments: list[SubtitleSegment],
        source_lang: str,
        glossary: dict[str, str] | None,
        options: TranslationOptions,
        client: FallbackTranslationClient,
        client_model: str,
        callbacks: TaskCallbacks,
    ) -> dict[int, str]:
        """当中文字幕大面积残留日文假名时，逐条请求 LLM 做中文化修复。

        少量专名或模型偶发保留会交给最终质量统计暴露；超过阈值时才二次请求，避免
        所有正常任务都额外消耗在线额度。
        """

        candidates = [
            segment for segment in segments
            if KANA_RE.search(translations.get(segment.index, ""))
        ]
        if len(candidates) <= self._kana_residue_limit(len(segments)):
            return translations

        callbacks.on_progress(
            85,
            0,
            f"正在修复中文假名残留：{len(candidates)} 条",
            {"translated_count": len(translations), "total_segments": len(segments)},
        )
        repaired: dict[int, str] = {}
        repair_batch_size = min(max(1, options.batch_size), 96) if options.batch_size > 0 else 96
        for offset in range(0, len(candidates), repair_batch_size):
            self._pause_gate(callbacks)
            batch = candidates[offset : offset + repair_batch_size]
            raw = client.translate_batch(
                TranslationRequest(
                    texts=[
                        (
                            "原文：{source}\n"
                            "当前译文：{current}\n"
                            "请改写为自然简体中文字幕，只输出中文译文，不要保留日文假名。"
                        ).format(
                            source=segment.text,
                            current=translations.get(segment.index, ""),
                        )
                        for segment in batch
                    ],
                    ids=[str(segment.index) for segment in batch],
                    options=InfraTranslationOptions(
                        source_language=source_lang,
                        target_language="zh",
                        timeout_seconds=float(self.config.get().get("llm", {}).get("timeout", 60)),
                        batch_size=len(batch),
                        extra={
                            "context": self._build_context(batch, segments, options),
                            "glossary": glossary or {},
                            "style": self.config.get().get("translation", {}).get("style", "natural_subtitle"),
                            "max_context_chars": 6000 if options.context_strategy != "off" else 0,
                        },
                    ),
                ),
                check_interrupt=lambda: self._raise_if_interrupted(callbacks),
            )
            aligned = self._validate_and_align(batch, raw)
            for segment in batch:
                text = aligned.get(segment.index, "").strip()
                # 二次修复仍含假名时不覆盖旧译文，让验证报告继续暴露残留风险。
                if text and not KANA_RE.search(text):
                    repaired[segment.index] = text
            callbacks.on_progress(
                88,
                int((offset + len(batch)) / len(candidates) * 100),
                f"已修复假名残留 {offset + len(batch)}/{len(candidates)}",
                {"translated_count": len(translations), "total_segments": len(segments)},
            )

        if not repaired:
            return translations
        translations.update(repaired)
        for segment in segments:
            if segment.index not in repaired:
                continue
            cache_key = self.cache.key(segment.text, source_lang, "zh", glossary, client_model)
            self.cache.set(cache_key, segment.text, repaired[segment.index], source_lang, "zh", client_model)
        self.checkpoints.save(source_path, translations, namespace=client_model)
        callbacks.on_batch_complete(repaired)
        return translations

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
    ) -> str:
        names: list[str] = []
        for item in client.clients:
            cfg = getattr(item, "config", None)
            names.append(
                str(
                    getattr(cfg, "model", None)
                    or getattr(cfg, "model_name", None)
                    or item.name
                )
            )
        signature = self._segment_signature(segments)
        return (
            f"{TRANSLATION_STRATEGY_VERSION}|"
            f"batch={options.batch_size}|chars={options.max_batch_chars}|"
            f"ctx={options.context_strategy}:{options.context_before}:{options.context_after}|"
            f"segments={signature}|"
            + "|".join(names)
        )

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
                        )
                    )
                )
            elif provider in {"openai_compatible", "openai-completions"}:
                clients.append(
                    OpenAICompatibleClient(
                        OpenAICompatibleConfig(
                            base_url=profile.get("base_url") or "",
                            api_key=profile.get("api_key") or "",
                            model=model_id,
                            system_prompt=profile.get("system_prompt") or OpenAICompatibleConfig.system_prompt,
                            thinking=profile.get("thinking") or "",
                            reasoning_effort=profile.get("reasoning_effort") or "",
                        )
                    )
                )
            elif provider == "google":
                clients.append(
                    GoogleTranslateClient(
                        GoogleTranslateConfig(api_key=profile.get("api_key") or "")
                    )
                )
            elif provider == "microsoft":
                clients.append(
                    MicrosoftTranslateClient(
                        MicrosoftTranslateConfig(
                            api_key=profile.get("api_key") or "",
                            region=profile.get("region") or "",
                        )
                    )
                )
            elif provider in {"mymemory", "mymemory_public"}:
                clients.append(MyMemoryClient(MyMemoryConfig()))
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
    ) -> None:
        translations.update(result)
        for segment in batch:
            zh = result.get(segment.index)
            if not zh:
                continue
            cache_key = self.cache.key(segment.text, source_lang, "zh", glossary, model)
            self.cache.set(cache_key, segment.text, zh, source_lang, "zh", model)
        self.checkpoints.save(source_path, translations, namespace=model)
        callbacks.on_batch_complete(result)
        callbacks.on_progress(
            80,
            int(len(translations) / total * 100),
            f"已翻译 {len(translations)}/{total}",
            {"translated_count": len(translations), "total_segments": total},
        )
