"""Raw JSON completion transport for the direct subtitle translation pipeline."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import os
import re
from typing import Any, Literal, Protocol, TypeVar

import httpx

from .errors import ProviderUnavailableError, TranslationInterrupted
from .remote_transport import RemoteTransport, RemoteTransportConfig, RemoteTransportError


InterruptChecker = Callable[[], None]
ValidationResult = TypeVar("ValidationResult")


class CompletionValidationError(ValueError):
    """A provider returned a complete response that violates the caller contract."""


class CompletionRetryableError(ProviderUnavailableError):
    """The output, rather than the service connection, needs a smaller retry."""


@dataclass(frozen=True, slots=True)
class CompletionResponse:
    text: str
    provider: str
    model: str = ""
    raw: Any = None
    finish_reason: str = ""

    def reasoning_metadata(self) -> dict[str, Any]:
        """Expose safe decision telemetry without persisting private chain-of-thought."""
        message: Mapping[str, Any] = {}
        if isinstance(self.raw, Mapping):
            choices = self.raw.get("choices")
            if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
                candidate = choices[0].get("message")
                if isinstance(candidate, Mapping):
                    message = candidate
        raw_reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
        if not isinstance(raw_reasoning, str) or not raw_reasoning.strip():
            return {"available": False}
        value = raw_reasoning.strip()
        return {
            "available": True,
            "characters": len(value),
            "digest": hashlib.sha256(value.encode("utf-8")).hexdigest()[:16],
        }


class CompletionClient(Protocol):
    """Minimal raw-text completion contract."""

    name: str

    def complete(
        self,
        prompt: str,
        *,
        system_prompt: str = "",
        check_interrupt: InterruptChecker | None = None,
        timeout: float | None = None,
        max_tokens: int | None = None,
        response_format: Mapping[str, Any] | None = None,
        thinking: str | None = None,
        reasoning_effort: str | None = None,
    ) -> CompletionResponse:
        ...


def _check_interrupt(check_interrupt: InterruptChecker | None) -> None:
    if check_interrupt is not None:
        check_interrupt()


def _safe_error(provider: str, exc: BaseException) -> str:
    """Remove credentials and response bodies from provider-facing errors."""

    message = str(exc)
    message = re.sub(r"(?i)(bearer\s+)[^\s,;]+", r"\1<redacted>", message)
    message = re.sub(r"(?i)(api[_-]?key|token|secret)(\s*[=:]\s*)[^\s,;]+", r"\1\2<redacted>", message)
    # URLs may contain query-string keys; keep only the endpoint origin/path.
    message = re.sub(r"([?&](?:key|api[_-]?key|token|secret)=)[^&\s]+", r"\1<redacted>", message)
    if len(message) > 300:
        message = message[:300] + "..."
    return f"{provider} 请求失败：{message}"


@dataclass(frozen=True, slots=True)
class OpenAICompletionConfig:
    base_url: str
    api_key: str
    model: str
    timeout: float = 180.0
    organization: str = ""
    thinking: str = ""
    reasoning_effort: str = ""
    extra_headers: Mapping[str, str] = field(default_factory=dict)
    auth_mode: Literal["bearer", "none"] = "bearer"
    allow_insecure_http: bool = False
    request_retries: int = 2
    max_output_tokens: int = 8192
    profile_id: str = ""
    system_prompt: str = ""


class OpenAICompatibleCompletionClient:
    name = "openai_compatible"

    def __init__(self, config: OpenAICompletionConfig, *, remote_transport: RemoteTransport | None = None) -> None:
        self.config = config
        self.profile_id = config.profile_id
        self._remote_transport = remote_transport
        self.usage_totals: dict[str, int] = {}
        self.last_transport_attempts = 0
        self.last_transport_status: int | None = None

    def _transport(self) -> RemoteTransport:
        if self._remote_transport is not None:
            return self._remote_transport
        self._remote_transport = RemoteTransport(
            RemoteTransportConfig(
                base_url=self.config.base_url,
                api_key=self.config.api_key,
                model=self.config.model,
                auth_mode=self.config.auth_mode,
                allow_insecure_http=self.config.allow_insecure_http,
                timeout=self.config.timeout,
                request_retries=self.config.request_retries,
            )
        )
        return self._remote_transport

    def complete(self, prompt: str, **options) -> CompletionResponse:
        self.recovery_attempts = []
        if getattr(self, "_recovered_without_thinking", False) and options.get("thinking") is None:
            options = dict(options, thinking="disabled", reasoning_effort="")
        try:
            return self._complete_once(prompt, **options)
        except CompletionRetryableError as exc:
            effective = options.get("thinking")
            if effective is None:
                effective = self.config.thinking
            if effective != "enabled":
                raise
            self.recovery_attempts.append(CompletionAttempt(
                self.name, self.config.model, False, str(exc), self.profile_id, "truncated", ""
            ))
            _check_interrupt(options.get("check_interrupt"))
            result = self._complete_once(prompt, **dict(options, thinking="disabled", reasoning_effort=""))
            self._recovered_without_thinking = True
            return result

    def _complete_once(
        self,
        prompt: str,
        *,
        system_prompt: str = "",
        check_interrupt: InterruptChecker | None = None,
        timeout: float | None = None,
        max_tokens: int | None = None,
        response_format: Mapping[str, Any] | None = None,
        thinking: str | None = None,
        reasoning_effort: str | None = None,
    ) -> CompletionResponse:
        _check_interrupt(check_interrupt)
        if self.config.auth_mode == "bearer" and not self.config.api_key:
            raise ProviderUnavailableError("openai_compatible 缺少 api_key")
        messages: list[dict[str, str]] = []
        system_prompt = "\n\n".join(part for part in (self.config.system_prompt.strip(), system_prompt) if part)
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        headers = dict(self.config.extra_headers)
        if self.config.organization:
            headers.setdefault("OpenAI-Organization", self.config.organization)
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": 0.1,
            "max_tokens": max_tokens if max_tokens is not None else self.config.max_output_tokens,
            "stream": False,
        }
        effective_thinking = thinking if thinking is not None else self.config.thinking
        effective_effort = reasoning_effort if reasoning_effort is not None else self.config.reasoning_effort
        if effective_thinking in {"enabled", "disabled"}:
            payload["thinking"] = {"type": effective_thinking}
        if effective_effort and effective_thinking != "disabled":
            payload["reasoning_effort"] = effective_effort
        if response_format is not None:
            payload["response_format"] = dict(response_format)
        transport = self._transport()
        try:
            data = transport.post_chat_completion(
                payload,
                headers=headers,
                timeout=timeout or self.config.timeout,
            )
        except RemoteTransportError as exc:
            raise ProviderUnavailableError(_safe_error(self.name, exc)) from exc
        finally:
            self.last_transport_attempts = int(getattr(transport, "last_attempts", 0) or 0)
            self.last_transport_status = getattr(transport, "last_status_code", None)
        usage = data.get("usage", {}) if isinstance(data, dict) else {}
        if isinstance(usage, dict):
            for key in ("prompt_tokens", "completion_tokens", "total_tokens", "prompt_cache_hit_tokens", "prompt_cache_miss_tokens"):
                if isinstance(usage.get(key), int) and usage[key] >= 0:
                    self.usage_totals[key] = self.usage_totals.get(key, 0) + usage[key]
        choices = data.get("choices") if isinstance(data, dict) else None
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise ProviderUnavailableError(f"{self.name} 返回缺少 choices")
        message = choices[0].get("message")
        finish_reason = str(choices[0].get("finish_reason") or "")
        if finish_reason in {"length", "max_tokens"}:
            usage = data.get("usage") or {}
            count = usage.get("completion_tokens") if isinstance(usage, dict) else None
            raise CompletionRetryableError(
                f"{self.name} 返回 finish_reason={finish_reason}，completion 不完整 (output_tokens={count if isinstance(count, int) else 'unknown'})"
            )
        if finish_reason != "stop":
            raise ProviderUnavailableError(
                f"{self.name} 返回 finish_reason={finish_reason or 'missing'}，completion 不完整"
            )
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise ProviderUnavailableError(f"{self.name} 返回内容为空")
        _check_interrupt(check_interrupt)
        return CompletionResponse(content, self.name, self.config.model, data, finish_reason)


@dataclass(frozen=True, slots=True)
class OllamaCompletionConfig:
    model: str
    base_url: str = "http://127.0.0.1:11434"
    timeout: float = 180.0
    keep_alive: str | None = None


class OllamaCompletionClient:
    name = "ollama"

    def __init__(self, config: OllamaCompletionConfig) -> None:
        self.config = config

    def complete(
        self,
        prompt: str,
        *,
        system_prompt: str = "",
        check_interrupt: InterruptChecker | None = None,
        timeout: float | None = None,
        max_tokens: int | None = None,
        response_format: Mapping[str, Any] | None = None,
        thinking: str | None = None,
        reasoning_effort: str | None = None,
    ) -> CompletionResponse:
        _check_interrupt(check_interrupt)
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        payload: dict[str, Any] = {
            "model": self.config.model,
            "stream": False,
            "messages": messages,
            "options": {"temperature": 0.1, "num_predict": max_tokens or 4096},
        }
        if thinking in {"enabled", "disabled"}:
            payload["think"] = thinking == "enabled"
        if response_format is not None:
            payload["format"] = "json"
        if self.config.keep_alive is not None:
            payload["keep_alive"] = self.config.keep_alive
        try:
            response = httpx.post(
                f"{self.config.base_url.rstrip('/')}/api/chat",
                json=payload,
                timeout=timeout or self.config.timeout,
            )
            response.raise_for_status()
            data = response.json()
        except Exception as exc:
            raise ProviderUnavailableError(_safe_error(self.name, exc)) from exc
        message = data.get("message") if isinstance(data, dict) else None
        if isinstance(data, dict) and data.get("done") is False:
            raise ProviderUnavailableError(f"{self.name} 返回未完成的 completion")
        done_reason = str(data.get("done_reason") or "") if isinstance(data, dict) else ""
        if done_reason in {"length", "max_tokens"}:
            raise ProviderUnavailableError(f"{self.name} 返回 done_reason={done_reason}，completion 不完整")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise ProviderUnavailableError(f"{self.name} 返回内容为空")
        _check_interrupt(check_interrupt)
        return CompletionResponse(content, self.name, self.config.model, data, done_reason)


@dataclass(frozen=True, slots=True)
class CompletionAttempt:
    provider: str
    model: str
    ok: bool
    error: str = ""
    profile_id: str = ""
    category: str = ""
    context: str = ""


class FallbackCompletionClient:
    name = "fallback"

    def __init__(self, clients: Sequence[CompletionClient], warnings: list[str] | None = None) -> None:
        self.clients = list(clients)
        self.warnings = warnings if warnings is not None else []
        self.last_attempts: list[CompletionAttempt] = []
        self.last_transport_attempts = 0
        self.last_transport_statuses: list[int] = []

    def _collect_transport_stats(self, client: CompletionClient) -> None:
        attempts = int(getattr(client, "last_transport_attempts", 0) or 0)
        if attempts > 0:
            self.last_transport_attempts += attempts
        status = getattr(client, "last_transport_status", None)
        if isinstance(status, int):
            self.last_transport_statuses.append(status)

    @property
    def usage_totals(self) -> dict[str, int]:
        totals: dict[str, int] = {}
        for client in self.clients:
            for key, value in getattr(client, "usage_totals", {}).items():
                totals[key] = totals.get(key, 0) + value
        return totals

    def complete(
        self,
        prompt: str,
        *,
        system_prompt: str = "",
        check_interrupt: InterruptChecker | None = None,
        timeout: float | None = None,
        max_tokens: int | None = None,
        response_format: Mapping[str, Any] | None = None,
        thinking: str | None = None,
        reasoning_effort: str | None = None,
    ) -> CompletionResponse:
        return self._complete(
            prompt,
            system_prompt=system_prompt,
            check_interrupt=check_interrupt,
            timeout=timeout,
            max_tokens=max_tokens,
            response_format=response_format,
            thinking=thinking,
            reasoning_effort=reasoning_effort,
        )

    def complete_validated(
        self,
        prompt: str,
        *,
        validator: Callable[[CompletionResponse], ValidationResult],
        attempt_context: str = "",
        system_prompt: str = "",
        check_interrupt: InterruptChecker | None = None,
        timeout: float | None = None,
        max_tokens: int | None = None,
        response_format: Mapping[str, Any] | None = None,
        thinking: str | None = None,
        reasoning_effort: str | None = None,
    ) -> CompletionResponse:
        return self._complete(
            prompt,
            validator=validator,
            attempt_context=attempt_context,
            system_prompt=system_prompt,
            check_interrupt=check_interrupt,
            timeout=timeout,
            max_tokens=max_tokens,
            response_format=response_format,
            thinking=thinking,
            reasoning_effort=reasoning_effort,
        )

    def _complete(
        self,
        prompt: str,
        *,
        validator: Callable[[CompletionResponse], Any] | None = None,
        attempt_context: str = "",
        system_prompt: str = "",
        check_interrupt: InterruptChecker | None = None,
        timeout: float | None = None,
        max_tokens: int | None = None,
        response_format: Mapping[str, Any] | None = None,
        thinking: str | None = None,
        reasoning_effort: str | None = None,
    ) -> CompletionResponse:
        self.last_attempts = []
        self.last_transport_attempts = 0
        self.last_transport_statuses = []
        if not self.clients:
            raise ProviderUnavailableError("没有可用的 completion provider")
        errors: list[str] = []
        retryable = False
        for client in self.clients:
            _check_interrupt(check_interrupt)
            provider = getattr(client, "name", client.__class__.__name__)
            model = getattr(getattr(client, "config", None), "model", "")
            profile_id = str(getattr(client, "profile_id", "") or "")
            try:
                try:
                    result = client.complete(
                        prompt,
                        system_prompt=system_prompt,
                        check_interrupt=check_interrupt,
                        timeout=timeout,
                        max_tokens=max_tokens,
                        response_format=response_format,
                        thinking=thinking,
                        reasoning_effort=reasoning_effort,
                    )
                except TypeError as exc:
                    # Small test/integration adapters often expose only prompt + check_interrupt.
                    if "unexpected keyword" not in str(exc) and "positional argument" not in str(exc):
                        raise
                    try:
                        result = client.complete(prompt, check_interrupt=check_interrupt)
                    except TypeError:
                        result = client.complete(prompt)
                if isinstance(result, str):
                    result = CompletionResponse(result, provider, model)
                if not isinstance(result, CompletionResponse) or not result.text.strip():
                    raise ProviderUnavailableError(f"{provider} 返回为空")
                if validator is not None:
                    validator(result)
            except TranslationInterrupted:
                raise
            except CompletionValidationError as exc:
                self._collect_transport_stats(client)
                retryable = True
                self.last_attempts.extend(getattr(client, "recovery_attempts", []))
                error = str(exc)
                errors.append(error)
                self.last_attempts.append(
                    CompletionAttempt(provider, model, False, error, profile_id, "validation", attempt_context)
                )
                continue
            except ProviderUnavailableError as exc:
                self._collect_transport_stats(client)
                self.last_attempts.extend(getattr(client, "recovery_attempts", []))
                retryable = retryable or isinstance(exc, CompletionRetryableError)
                error = str(exc)
                errors.append(error)
                self.last_attempts.append(
                    CompletionAttempt(provider, model, False, error, profile_id, "provider", attempt_context)
                )
                continue
            self._collect_transport_stats(client)
            recovered = getattr(client, "recovery_attempts", [])
            self.last_attempts.extend(recovered)
            if recovered:
                warning = f"服务 {profile_id or model} 的思考输出达到上限；本任务已关闭该服务的思考后重试，输出预算保持不变。"
                if warning not in self.warnings:
                    self.warnings.append(warning)
            self.last_attempts.append(
                CompletionAttempt(result.provider, result.model, True, "", profile_id, "", attempt_context)
            )
            return result
        error_type = CompletionRetryableError if retryable else ProviderUnavailableError
        raise error_type("所有 completion fallback 均失败：" + "；".join(errors[:3]))


SUPPORTED_PROVIDERS = {"ollama", "openai", "openai-compatible", "openai_compatible", "openai-completions", "openai_completions"}
UNSUPPORTED_TRANSLATION_PROVIDERS = {"local_ct2", "google", "microsoft", "mymemory", "local", "ct2"}


def _profile_provider(profile: Mapping[str, Any]) -> str:
    return str(profile.get("provider") or profile.get("api") or "").strip().lower()


def build_completion_client(config_manager_or_config: Any, warnings: list[str] | None = None) -> FallbackCompletionClient:
    """Build a raw completion fallback chain from a ConfigManager-like object."""

    warnings = warnings if warnings is not None else []
    config = config_manager_or_config.get() if not isinstance(config_manager_or_config, Mapping) and hasattr(config_manager_or_config, "get") else config_manager_or_config
    config = config if isinstance(config, Mapping) else {}
    llm = config.get("llm") if isinstance(config.get("llm"), Mapping) else {}
    profiles = llm.get("profiles") if isinstance(llm.get("profiles"), Mapping) else {}
    chain = llm.get("fallback_chain") if isinstance(llm.get("fallback_chain"), Sequence) and not isinstance(llm.get("fallback_chain"), (str, bytes)) else []
    clients: list[CompletionClient] = []
    for name in chain:
        profile = profiles.get(name) if isinstance(profiles, Mapping) else None
        if not isinstance(profile, Mapping):
            warnings.append(f"completion profile {name!r} 不存在，已跳过")
            continue
        provider = _profile_provider(profile)
        if provider in UNSUPPORTED_TRANSLATION_PROVIDERS:
            warnings.append(f"completion 不支持 provider={provider}（profile={name}），已跳过")
            continue
        model = str(profile.get("model") or profile.get("model_id") or "")
        try:
            if provider == "ollama":
                if not model:
                    raise ValueError("缺少 model")
                clients.append(OllamaCompletionClient(OllamaCompletionConfig(model=model, base_url=str(profile.get("base_url") or "http://127.0.0.1:11434"), timeout=float(profile.get("timeout") or llm.get("timeout") or 180))))
            elif provider in SUPPORTED_PROVIDERS:
                auth_mode = str(profile.get("auth_mode") or "bearer")
                if auth_mode not in {"bearer", "none"}:
                    raise ValueError("auth_mode 必须为 bearer 或 none")
                configured_key = str(profile.get("api_key") or "")
                env_name = str(profile.get("api_key_env") or "").strip()
                api_key = os.environ.get(env_name, "") if env_name else configured_key
                if auth_mode == "bearer" and not api_key:
                    raise ValueError("缺少 api_key")
                clients.append(OpenAICompatibleCompletionClient(OpenAICompletionConfig(
                    base_url=str(profile.get("base_url") or ""),
                    api_key=api_key,
                    model=model,
                    timeout=float(profile.get("timeout") or llm.get("timeout") or 180),
                    thinking=str(profile.get("thinking") or ""),
                    reasoning_effort=str(profile.get("reasoning_effort") or ""),
                    auth_mode=auth_mode,  # type: ignore[arg-type]
                    allow_insecure_http=bool(profile.get("allow_insecure_http", False)),
                    request_retries=int(profile.get("request_retries", 2)),
                    max_output_tokens=int(profile.get("max_output_tokens", 8192)),
                    profile_id=str(name),
                    system_prompt=str(profile.get("system_prompt") or ""),
                )))
            else:
                warnings.append(f"completion 不支持 provider={provider or '<empty>'}（profile={name}），已跳过")
        except (TypeError, ValueError) as exc:
            warnings.append(f"completion profile {name!r} 无效：{exc}")
    return FallbackCompletionClient(clients, warnings)


# Friendly aliases used by integrations and tests.
create_completion_client = build_completion_client
OpenAICompatibleClient = OpenAICompatibleCompletionClient
OllamaClient = OllamaCompletionClient
OpenAICompatibleConfig = OpenAICompletionConfig
OllamaConfig = OllamaCompletionConfig
create_completion_fallback = build_completion_client
CompletionFallbackClient = FallbackCompletionClient
