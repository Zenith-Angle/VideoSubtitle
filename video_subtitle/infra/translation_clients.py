"""翻译 provider 与 fallback 客户端。

所有网络 provider 都使用显式配置，不读取硬编码密钥；本地 CT2 provider
只读取 models 目录中的既有模型文件。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any, Callable

import httpx

from .errors import ProviderError, ProviderUnavailableError, TranslationInterrupted
from .model_assets import require_model_asset
from .models import TranslationOptions, TranslationRequest, TranslationResponse
from .ollama_runtime import OllamaRuntimeOptions, ensure_ollama_model, ensure_ollama_server


InterruptChecker = Callable[[], None]


class TranslationClient(ABC):
    name: str

    @abstractmethod
    def translate_batch(self, request: TranslationRequest, *, check_interrupt: InterruptChecker | None = None) -> TranslationResponse:
        """批量翻译文本。"""


def _check_interrupt(check_interrupt: InterruptChecker | None) -> None:
    if check_interrupt is not None:
        check_interrupt()


def _ensure_non_empty(texts: list[str]) -> None:
    if not texts:
        raise ProviderError("翻译请求为空")


class TranslationIntegrityError(ProviderError):
    """provider 返回了无法与请求逐条对应的结果。

    这是 ``FallbackTranslationClient`` 可识别的 retryable provider error；
    它与网络不可用一样会触发下一个 provider，但不会伪造缺失译文。
    """


def _validate_positional_translations(
    items: Sequence[Any] | None,
    expected_count: int,
    provider: str,
) -> list[str]:
    """严格校验按输入位置返回的 provider 结果。"""

    if items is None or isinstance(items, (str, bytes, bytearray)):
        raise TranslationIntegrityError(f"{provider} 返回结构无效")
    if len(items) != expected_count:
        raise TranslationIntegrityError(
            f"{provider} 返回数量不匹配：期望 {expected_count}，实际 {len(items)}"
        )
    normalized: list[str] = []
    for index, item in enumerate(items, start=1):
        if not isinstance(item, str) or not item.strip():
            raise TranslationIntegrityError(f"{provider} 第 {index} 条译文为空")
        normalized.append(item.strip())
    return normalized


@dataclass(frozen=True)
class LocalCTranslate2Config:
    model_name: str = "nllb-200-distilled-600m-ct2"
    tokenizer_name: str | None = None
    device: str = "auto"
    compute_type: str = "auto"
    max_decoding_length: int = 512
    beam_size: int = 4


class LocalCTranslate2Client(TranslationClient):
    name = "local_ct2"

    def __init__(self, model_dir: str | Path | None = None, config: LocalCTranslate2Config | None = None) -> None:
        self.model_dir = model_dir
        self.config = config or LocalCTranslate2Config()
        self._translator: Any | None = None
        self._tokenizer: Any | None = None

    def _load(self) -> tuple[Any, Any, Path]:
        if self._translator is not None and self._tokenizer is not None:
            return self._translator, self._tokenizer, require_model_asset(self.model_dir, self.config.model_name)
        try:
            import ctranslate2
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise ProviderUnavailableError("缺少可选依赖 ctranslate2 或 transformers，无法启用 local_ct2") from exc

        model_path = require_model_asset(self.model_dir, self.config.model_name)
        tokenizer_path = model_path if self.config.tokenizer_name is None else require_model_asset(self.model_dir, self.config.tokenizer_name)
        self._translator = ctranslate2.Translator(
            str(model_path),
            device=self.config.device,
            compute_type=self.config.compute_type,
        )
        # local_files_only 禁止 tokenizer 从 HuggingFace 在线下载。
        self._tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path), local_files_only=True)
        return self._translator, self._tokenizer, model_path

    def translate_batch(self, request: TranslationRequest, *, check_interrupt: InterruptChecker | None = None) -> TranslationResponse:
        _ensure_non_empty(request.texts)
        translator, tokenizer, model_path = self._load()
        _check_interrupt(check_interrupt)

        options = request.options
        source_lang = options.source_language
        target_lang = options.target_language
        tokenized = []
        for text in request.texts:
            _check_interrupt(check_interrupt)
            normalized = text.strip()
            if not normalized:
                tokenized.append([])
                continue
            if "nllb" in self.config.model_name.lower() and source_lang != "auto":
                tokenizer.src_lang = _nllb_lang_code(source_lang)
            tokenized.append(tokenizer.convert_ids_to_tokens(tokenizer.encode(normalized)))

        target_prefix: list[list[str]] | None = None
        if "nllb" in self.config.model_name.lower():
            target_prefix = [[_nllb_lang_code(target_lang)] for _ in tokenized]

        results = translator.translate_batch(
            tokenized,
            target_prefix=target_prefix,
            beam_size=self.config.beam_size,
            max_decoding_length=self.config.max_decoding_length,
        )
        if len(results) != len(request.texts):
            raise TranslationIntegrityError(
                f"{self.name} 返回数量不匹配：期望 {len(request.texts)}，实际 {len(results)}"
            )
        translations: list[str] = []
        for result_index, result in enumerate(results):
            tokens = result.hypotheses[0] if result.hypotheses else []
            if target_prefix and tokens and tokens[0] == target_prefix[result_index][0]:
                tokens = tokens[1:]
            translations.append(tokenizer.decode(tokenizer.convert_tokens_to_ids(tokens), skip_special_tokens=True).strip())
        translations = _validate_positional_translations(translations, len(request.texts), self.name)
        return TranslationResponse(translations=translations, provider=self.name, model=str(model_path))


def _nllb_lang_code(language: str) -> str:
    mapping = {
        "zh": "zho_Hans",
        "zh-cn": "zho_Hans",
        "zh_hans": "zho_Hans",
        "en": "eng_Latn",
        "ja": "jpn_Jpan",
        "jp": "jpn_Jpan",
        "ko": "kor_Hang",
        "fr": "fra_Latn",
        "de": "deu_Latn",
        "es": "spa_Latn",
        "ru": "rus_Cyrl",
    }
    return mapping.get(language.lower(), language)


# 统一的字幕翻译系统提示词（Ollama / OpenAI 共用）
SUBTITLE_SYSTEM_PROMPT = (
    "你是资深日中影视字幕译者和成片字幕校对，正在翻译一整部影片的 SRT 字幕。"
    "请把每条字幕当作同一部影片中的连续对白处理，利用全片上下文保持人物关系、称呼、"
    "语气推进、成人场景术语和前后指代一致。\n\n"
    "翻译目标：\n"
    "1. 输出自然、顺口、像真实中文字幕的简体中文，不写成外文逐字解释。\n"
    "2. 成人内容必须按原意准确翻译，不回避、不净化、不额外发挥；粗俗程度与原文一致。\n"
    "3. 保留人物情绪：犹豫、羞耻、撒娇、命令、兴奋、拒绝、疼痛、喘息和停顿都要自然体现。\n"
    "4. 全片反复出现的称呼、演员名、角色关系和成人术语要保持一致。\n"
    "5. 字幕可能来自 ASR/OCR，存在同音误写或乱码；如果上下文证据充分，可以修正为更合理的中文，"
    "例如多人成人场景中的“林間/リンカン”通常不要译成森林或野外，而应按“轮奸/乱交/多人场景”理解。\n"
    "6. 但不要凭空改写当前字幕：当前条目明确出现的人名、称呼、专有词优先；只有明显是 ASR/OCR 错误时才按语境修正。\n"
    "7. 日语省略主语时，中文也优先自然省略；只有影响理解时才补出主语。\n"
    "8. 拟声词、语气词、重复短句按中文字幕习惯处理，可以压缩，但不能漏掉关键含义。\n\n"
    "翻译前整理：\n"
    "1. 输入字幕已由程序整理过时间轴和切分，每条字幕应在当前条目内完成校对式翻译。\n"
    "2. 翻译前先在心里整理原文：修正常见 ASR/OCR 同音误写、重复口癖和断句不顺，但必须有上下文证据。\n"
    "3. 可以把冗余重复压缩成自然中文字幕，但不得删掉关键动作、否定、称呼、对象、数量和情绪。\n"
    "4. 时间轴和条目切分由程序负责，你只能输出当前条目的中文译文。\n\n"
    "硬性格式：\n"
    "1. 输入几条就必须输出几条，不能合并、拆分、跳过或新增条目。\n"
    "2. 每行必须是 \"序号. 中文译文\"，序号从 1 连续到本批最后一条。\n"
    "3. 只输出译文列表；不要输出解释、括号注释、Markdown、JSON、时间轴或原文。\n"
    "4. 译文中不得残留日文假名；确需保留名称时使用中文常见译名、汉字或音译。"
)

SAKURA_SYSTEM_PROMPT = (
    "你是一个视觉小说翻译模型，可以通顺地使用给定的术语表以指定的风格将日文翻译成简体中文，"
    "并联系上下文正确使用人称代词，注意不要混淆使役态和被动态的主语和宾语，不要擅自添加原文中"
    "没有的特殊符号，也不要擅自增加或减少换行。"
)


@dataclass(frozen=True)
class OllamaClientConfig:
    model: str
    base_url: str = "http://127.0.0.1:11434"
    system_prompt: str = SUBTITLE_SYSTEM_PROMPT
    prompt_format: str = "numbered"
    temperature: float = 0.2
    top_p: float | None = None
    think: bool | None = None
    runtime: OllamaRuntimeOptions = field(default_factory=OllamaRuntimeOptions)


class OllamaClient(TranslationClient):
    name = "ollama"

    def __init__(self, config: OllamaClientConfig) -> None:
        self.config = config

    @property
    def effective_system_prompt(self) -> str:
        if self.config.prompt_format == "sakura" and self.config.system_prompt == SUBTITLE_SYSTEM_PROMPT:
            return SAKURA_SYSTEM_PROMPT
        return self.config.system_prompt

    def translate_batch(self, request: TranslationRequest, *, check_interrupt: InterruptChecker | None = None) -> TranslationResponse:
        _ensure_non_empty(request.texts)
        _check_interrupt(check_interrupt)
        runtime = OllamaRuntimeOptions(
            base_url=self.config.base_url,
            startup_timeout_seconds=self.config.runtime.startup_timeout_seconds,
            request_timeout_seconds=request.options.timeout_seconds,
            auto_start=self.config.runtime.auto_start,
            auto_pull=self.config.runtime.auto_pull,
        )
        ensure_ollama_model(self.config.model, runtime)
        max_output_tokens = max(256, len(request.texts) * 80 + 200)
        system_prompt = self.effective_system_prompt
        user_prompt = (
            _format_sakura_prompt(request.texts, request.options)
            if self.config.prompt_format == "sakura"
            else _format_numbered_prompt(request.texts, request.options)
        )
        model_options: dict[str, Any] = {
            "temperature": self.config.temperature,
            "num_predict": max_output_tokens,
        }
        if self.config.top_p is not None:
            model_options["top_p"] = self.config.top_p
        payload = {
            "model": self.config.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "options": model_options,
        }
        if self.config.think is not None:
            payload["think"] = self.config.think
        try:
            response = httpx.post(
                f"{self.config.base_url.rstrip('/')}/api/chat",
                json=payload,
                timeout=request.options.timeout_seconds,
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise ProviderUnavailableError(f"Ollama 请求失败：{exc}") from exc
        data = response.json()
        message = data.get("message") if isinstance(data, dict) else None
        content = message.get("content", "") if isinstance(message, dict) else ""
        if self.config.prompt_format == "sakura":
            translations = _parse_sakura_response(content, len(request.texts), provider=self.name)
        else:
            translations = _parse_numbered_response(content, len(request.texts), provider=self.name)
        return TranslationResponse(translations=translations, provider=self.name, model=self.config.model, raw=data)


@dataclass(frozen=True)
class OpenAICompatibleConfig:
    base_url: str
    api_key: str
    model: str
    system_prompt: str = SUBTITLE_SYSTEM_PROMPT
    thinking: str = ""
    reasoning_effort: str = ""


class OpenAICompatibleClient(TranslationClient):
    name = "openai_compatible"

    def __init__(self, config: OpenAICompatibleConfig) -> None:
        self.config = config

    def translate_batch(self, request: TranslationRequest, *, check_interrupt: InterruptChecker | None = None) -> TranslationResponse:
        _ensure_non_empty(request.texts)
        _check_interrupt(check_interrupt)
        if not self.config.api_key:
            raise ProviderUnavailableError("openai_compatible 缺少 api_key")

        # 动态计算 max_tokens：每条译文预留 ~80 tokens（约 20 汉字×4 token）加安全余量
        max_output_tokens = max(256, len(request.texts) * 80 + 200)
        payload = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": self.config.system_prompt},
                {"role": "user", "content": _format_numbered_prompt(request.texts, request.options)},
            ],
            "temperature": 0.2,
            "max_tokens": max_output_tokens,
            "stream": False,
        }
        if self.config.thinking in {"enabled", "disabled"}:
            # DeepSeek V4 默认可能启用 thinking；字幕翻译的 Flash 档位默认关闭，
            # 让延迟和输出形态更接近旧 deepseek-chat 的非思考模式。
            payload["thinking"] = {"type": self.config.thinking}
        if self.config.reasoning_effort:
            # 仅在用户显式配置时发送 reasoning_effort，避免影响默认 Flash 请求。
            payload["reasoning_effort"] = self.config.reasoning_effort
        try:
            response = httpx.post(
                f"{self.config.base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {self.config.api_key}"},
                json=payload,
                timeout=request.options.timeout_seconds,
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise ProviderUnavailableError(f"openai_compatible 请求失败：{exc}") from exc
        data = response.json()
        choices = data.get("choices") if isinstance(data, dict) else None
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise TranslationIntegrityError(f"{self.name} 返回缺少 choices")
        choice = choices[0]
        message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
        content = message.get("content", "")

        # 检查是否因 max_tokens 不足被截断
        finish_reason = choice.get("finish_reason", "")
        translations = _parse_numbered_response(content, len(request.texts), provider=self.name)
        if finish_reason == "length":
            raise ProviderError(
                f"DeepSeek 输出被截断（finish_reason=length），"
                f"期望 {len(request.texts)} 条，建议减小 batch_size"
            )

        return TranslationResponse(
            translations=translations,
            provider=self.name,
            model=self.config.model,
            raw=data,
        )


@dataclass(frozen=True)
class GoogleTranslateConfig:
    api_key: str
    endpoint: str = "https://translation.googleapis.com/language/translate/v2"


class GoogleTranslateClient(TranslationClient):
    name = "google"

    def __init__(self, config: GoogleTranslateConfig) -> None:
        self.config = config

    def translate_batch(self, request: TranslationRequest, *, check_interrupt: InterruptChecker | None = None) -> TranslationResponse:
        _ensure_non_empty(request.texts)
        _check_interrupt(check_interrupt)
        if not self.config.api_key:
            raise ProviderUnavailableError("Google Translate 缺少 api_key")
        payload = {
            "q": request.texts,
            "target": request.options.target_language,
            "format": "text",
            "key": self.config.api_key,
        }
        if request.options.source_language != "auto":
            payload["source"] = request.options.source_language
        try:
            response = httpx.post(self.config.endpoint, data=payload, timeout=request.options.timeout_seconds)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise ProviderUnavailableError(f"Google Translate 请求失败：{exc}") from exc
        data = response.json()
        data_payload = data.get("data") if isinstance(data, dict) else None
        raw_items = data_payload.get("translations", []) if isinstance(data_payload, dict) else []
        translations = [
            item.get("translatedText", "") if isinstance(item, dict) else ""
            for item in raw_items
        ]
        translations = _validate_positional_translations(translations, len(request.texts), self.name)
        return TranslationResponse(translations=translations, provider=self.name, raw=data)


@dataclass(frozen=True)
class MicrosoftTranslateConfig:
    api_key: str
    region: str
    endpoint: str = "https://api.cognitive.microsofttranslator.com"


class MicrosoftTranslateClient(TranslationClient):
    name = "microsoft"

    def __init__(self, config: MicrosoftTranslateConfig) -> None:
        self.config = config

    def translate_batch(self, request: TranslationRequest, *, check_interrupt: InterruptChecker | None = None) -> TranslationResponse:
        _ensure_non_empty(request.texts)
        _check_interrupt(check_interrupt)
        if not self.config.api_key:
            raise ProviderUnavailableError("Microsoft Translator 缺少 api_key")
        params = {"api-version": "3.0", "to": request.options.target_language}
        if request.options.source_language != "auto":
            params["from"] = request.options.source_language
        headers = {
            "Ocp-Apim-Subscription-Key": self.config.api_key,
            "Ocp-Apim-Subscription-Region": self.config.region,
            "Content-Type": "application/json",
        }
        try:
            response = httpx.post(
                f"{self.config.endpoint.rstrip('/')}/translate",
                params=params,
                headers=headers,
                json=[{"text": item} for item in request.texts],
                timeout=request.options.timeout_seconds,
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise ProviderUnavailableError(f"Microsoft Translator 请求失败：{exc}") from exc
        data = response.json()
        translations: list[str] = []
        for item in data if isinstance(data, list) else []:
            entries = item.get("translations") if isinstance(item, dict) else None
            first = entries[0] if isinstance(entries, list) and entries else None
            translations.append(first.get("text", "") if isinstance(first, dict) else "")
        translations = _validate_positional_translations(translations, len(request.texts), self.name)
        return TranslationResponse(translations=translations, provider=self.name, raw=data)


@dataclass(frozen=True)
class MyMemoryConfig:
    endpoint: str = "https://api.mymemory.translated.net/get"
    email: str | None = None


class MyMemoryClient(TranslationClient):
    name = "mymemory"

    def __init__(self, config: MyMemoryConfig | None = None) -> None:
        self.config = config or MyMemoryConfig()

    def translate_batch(self, request: TranslationRequest, *, check_interrupt: InterruptChecker | None = None) -> TranslationResponse:
        _ensure_non_empty(request.texts)
        translations: list[str] = []
        raw: list[Any] = []
        source = "auto" if request.options.source_language == "auto" else request.options.source_language
        langpair = f"{source}|{request.options.target_language}"
        for text in request.texts:
            _check_interrupt(check_interrupt)
            params = {"q": text, "langpair": langpair}
            if self.config.email:
                params["de"] = self.config.email
            try:
                response = httpx.get(self.config.endpoint, params=params, timeout=request.options.timeout_seconds)
                response.raise_for_status()
            except httpx.HTTPError as exc:
                raise ProviderUnavailableError(f"MyMemory 请求失败：{exc}") from exc
            data = response.json()
            raw.append(data)
            response_data = data.get("responseData") if isinstance(data, dict) else None
            translations.append(
                response_data.get("translatedText", "")
                if isinstance(response_data, dict)
                else ""
            )
        translations = _validate_positional_translations(translations, len(request.texts), self.name)
        return TranslationResponse(translations=translations, provider=self.name, raw=raw)


@dataclass(frozen=True)
class FallbackAttempt:
    provider: str
    ok: bool
    error: str | None = None


class FallbackTranslationClient(TranslationClient):
    name = "fallback"

    def __init__(self, clients: list[TranslationClient]) -> None:
        if not clients:
            raise ValueError("fallback clients 不能为空")
        self.clients = clients
        self.last_attempts: list[FallbackAttempt] = []

    def translate_batch(self, request: TranslationRequest, *, check_interrupt: InterruptChecker | None = None) -> TranslationResponse:
        errors: list[str] = []
        self.last_attempts = []
        for client in self.clients:
            _check_interrupt(check_interrupt)
            try:
                response = client.translate_batch(request, check_interrupt=check_interrupt)
                translations = _validate_positional_translations(
                    getattr(response, "translations", None),
                    len(request.texts),
                    client.name,
                )
                self.last_attempts.append(FallbackAttempt(provider=client.name, ok=True))
                return TranslationResponse(
                    translations=translations,
                    provider=client.name,
                    model=response.model,
                    raw={"attempts": [item.__dict__ for item in self.last_attempts], "response": response.raw},
                )
            except TranslationInterrupted:
                raise
            except ProviderError as exc:
                safe_error = _redact_provider_error(str(exc))
                message = f"{client.name}: {safe_error}"
                errors.append(message)
                self.last_attempts.append(FallbackAttempt(provider=client.name, ok=False, error=safe_error))
        raise ProviderError("所有翻译 fallback 均失败：" + "；".join(errors))


def _redact_provider_error(message: str) -> str:
    """保留可操作错误摘要，同时避免把凭据带入 fallback 日志。"""

    redacted = re.sub(
        r"(?i)(api[-_ ]?key|authorization|bearer|token|secret|password)\s*[:=]\s*[^\s,;]+",
        r"\1=<redacted>",
        message,
    )
    redacted = re.sub(r"\bsk-[A-Za-z0-9_-]{8,}\b", "<redacted>", redacted)
    return redacted[:500]


def _format_numbered_prompt(texts: list[str], options: TranslationOptions) -> str:
    """构建翻译请求的 user prompt，支持整片语境、上下文和术语表注入。

    结构：翻译指令 → 术语表（可选）→ 前后文参考（可选）→ 待译条目
    """
    parts: list[str] = []
    source_label = _lang_display_name(options.source_language)
    target_label = _lang_display_name(options.target_language)

    # 翻译指令
    parts.append(f"请将“待翻译条目”作为同一部影片中的连续 {source_label} SRT 字幕翻译为 {target_label}。")
    parts.append("这些条目已完成程序化时间轴整理；你需要先做字幕校对式文本整理，再翻译为自然中文字幕。")
    parts.append("利用整片语境处理称呼、术语、ASR/OCR 同音误写和成人场景表达，但不要无证据改写。")
    parts.append("严格逐条对应，不能改变条数、合并、拆分或输出时间轴；按 \"序号. 译文\" 格式输出，禁止残留日文假名。")

    # 风格提示
    style = str(options.extra.get("style", "natural_subtitle"))
    if style == "natural_subtitle":
        parts.append("翻译风格要求：自然口语化，符合成片中文字幕习惯，简洁流畅。")
    elif style == "literal":
        parts.append("翻译风格要求：尽量直译，保留原文结构。")
    parts.append("短句优先短译，长句可压缩到便于阅读；不要为了字数限制牺牲关键含义。")
    parts.append("可压缩明显重复口癖和断句噪声，但必须保留关键含义、对象、否定和情绪。")
    parts.append("不要输出任何额外解释、标注或时间轴。")

    # 术语表
    glossary: dict[str, str] = options.extra.get("glossary", {})
    if glossary:
        parts.append("术语表（请严格使用以下译名）：")
        for src, tgt in glossary.items():
            parts.append(f"  {src} → {tgt}")

    # 上下文（前后若干条已译/将译字幕，帮助 LLM 理解语境）
    context: list[dict] | None = options.extra.get("context")
    if context:
        context_lines = [
            c["text"] for c in context
            if c["text"] not in texts  # 避免待译条目和上下文重复
        ]
        if context_lines:
            # DeepSeek 等大上下文模型可以利用更长前后文；本地/小模型仍通过上限避免撑爆。
            MAX_CONTEXT_CHARS = int(options.extra.get("max_context_chars", 600))
            trimmed: list[str] = []
            running = 0
            for line in reversed(context_lines):
                if running + len(line) > MAX_CONTEXT_CHARS:
                    break
                trimmed.insert(0, line)
                running += len(line)
            if trimmed:
                parts.append("前文参考：")
                parts.extend(f"  {line}" for line in trimmed)

    # 编号条目
    parts.append("待翻译条目：")
    for index, text in enumerate(texts, start=1):
        parts.append(f"  {index}. {text}")

    parts.append("请输出译文：")
    return "\n".join(parts)


def _lang_display_name(code: str) -> str:
    """语言代码 → 中文显示名。"""
    mapping: dict[str, str] = {
        "auto": "原文",
        "zh": "中文",
        "zh-cn": "简体中文",
        "zh-tw": "繁体中文",
        "en": "英语",
        "ja": "日语",
        "jp": "日语",
        "ko": "韩语",
        "fr": "法语",
        "de": "德语",
        "es": "西班牙语",
        "ru": "俄语",
    }
    return mapping.get(code.lower(), code)


def _format_sakura_prompt(texts: list[str], options: TranslationOptions) -> str:
    glossary = options.extra.get("glossary") or {}
    parts = ["参考以下术语表（可为空，格式为src->dst #备注）："]
    if isinstance(glossary, dict):
        parts.extend(f"{source}->{target}" for source, target in glossary.items())
    parts.append("根据以上术语表的对应关系和备注，将下面的文本从日文翻译成简体中文：")
    parts.extend(texts)
    return "\n".join(parts)


def _parse_sakura_response(content: str, expected_count: int, *, provider: str) -> list[str]:
    if not isinstance(content, str) or not content.strip():
        raise TranslationIntegrityError(f"{provider} 返回为空")
    lines = [line.strip() for line in content.strip().splitlines()]
    return _validate_positional_translations(lines, expected_count, provider)


def _parse_numbered_response(
    content: str,
    expected_count: int,
    *,
    provider: str = "llm",
) -> list[str]:
    """解析并严格校验编号型 LLM 响应。

    编号可以乱序，但必须覆盖 ``1..expected_count`` 且每个编号唯一、内容非空。
    只有单条请求允许返回未编号的纯文本，便于兼容简单自定义 adapter。
    """

    if expected_count <= 0:
        raise TranslationIntegrityError(f"{provider} 请求条数无效：{expected_count}")
    if not isinstance(content, str):
        raise TranslationIntegrityError(f"{provider} 返回译文类型无效")
    text = content.strip()
    if not text:
        raise TranslationIntegrityError(f"{provider} 返回为空")

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    parsed: dict[int, str] = {}
    numbered_seen = False
    unnumbered_lines: list[str] = []
    for line in lines:
        match = re.match(r"^(\d+)\s*[\.、]\s*(.*)$", line)
        if match is None:
            if re.match(r"^\d+\s*[\)\]）]", line):
                raise TranslationIntegrityError(f"{provider} 返回编号格式无效")
            unnumbered_lines.append(line)
            continue
        numbered_seen = True
        item_id = int(match.group(1))
        if item_id < 1 or item_id > expected_count:
            raise TranslationIntegrityError(
                f"{provider} 返回越界编号：{item_id}（期望 1..{expected_count}）"
            )
        if item_id in parsed:
            raise TranslationIntegrityError(f"{provider} 返回重复编号：{item_id}")
        translated = match.group(2).strip()
        if not translated:
            raise TranslationIntegrityError(f"{provider} 第 {item_id} 条译文为空")
        parsed[item_id] = translated

    if numbered_seen:
        if unnumbered_lines:
            raise TranslationIntegrityError(f"{provider} 返回包含未编号条目")
        missing = [str(index) for index in range(1, expected_count + 1) if index not in parsed]
        if missing:
            raise TranslationIntegrityError(f"{provider} 返回缺失编号：{','.join(missing[:10])}")
        return [parsed[index] for index in range(1, expected_count + 1)]
    if expected_count == 1:
        return _validate_positional_translations([text], 1, provider)
    raise TranslationIntegrityError(f"{provider} 返回缺少可识别编号")


def _align_count(items: list[str], expected_count: int) -> list[str]:
    """兼容旧内部调用名，但不再通过截断或补空修复 provider 缺陷。"""

    return _validate_positional_translations(items, expected_count, "provider")
