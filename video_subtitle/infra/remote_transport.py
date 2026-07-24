"""Safe, reusable transport for OpenAI-compatible chat completion endpoints."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import timezone
from email.utils import parsedate_to_datetime
import ipaddress
import random
import time
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx


class RemoteTransportError(RuntimeError):
    """A remote request failed without exposing credentials or response content."""


@dataclass(frozen=True, slots=True)
class RemoteTransportConfig:
    """Connection settings for an OpenAI-compatible API root URL."""

    base_url: str
    api_key: str = ""
    model: str = ""
    auth_mode: Literal["bearer", "none"] = "bearer"
    allow_insecure_http: bool = False
    timeout: float = 180.0
    request_retries: int = 2


def _is_local_insecure_host(host: str) -> bool:
    normalized = host.rstrip(".").lower()
    if normalized in {"localhost", "host.docker.internal"}:
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


def validated_base_url(config: RemoteTransportConfig) -> str:
    raw = config.base_url.strip()
    if not raw or any(char.isspace() or ord(char) < 32 or ord(char) == 127 for char in raw) or "\\" in raw:
        raise RemoteTransportError("远端地址无效")
    parsed = urlsplit(raw)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise RemoteTransportError("远端地址无效")
    try:
        parsed.port
    except ValueError:
        raise RemoteTransportError("远端地址无效") from None
    if parsed.username is not None or parsed.password is not None or "?" in raw or "#" in raw:
        raise RemoteTransportError("远端地址无效")
    if parsed.scheme == "http" and (not config.allow_insecure_http or not _is_local_insecure_host(parsed.hostname)):
        raise RemoteTransportError("远端地址必须使用 HTTPS")
    path = parsed.path.rstrip("/")
    if path.endswith("/chat/completions"):
        raise RemoteTransportError("远端地址必须是 API 根路径")
    return f"{parsed.scheme}://{parsed.netloc}{path}"


def _retry_after_seconds(value: str | None, now: Callable[[], float]) -> float | None:
    if not value:
        return None
    try:
        return min(60.0, max(0.0, float(value)))
    except ValueError:
        pass
    try:
        retry_at = parsedate_to_datetime(value)
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=timezone.utc)
        return min(60.0, max(0.0, retry_at.timestamp() - now()))
    except (TypeError, ValueError, IndexError, OverflowError):
        return None


class RemoteTransport:
    """POST JSON to a validated chat-completions endpoint.

    ``transport``, ``client_factory``, ``sleep`` and ``clock`` are injectable so
    callers can exercise every network path without making a real request.
    """

    def __init__(
        self,
        config: RemoteTransportConfig,
        *,
        transport: httpx.BaseTransport | None = None,
        client_factory: Callable[..., httpx.Client] = httpx.Client,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.time,
        jitter: Callable[[], float] = random.random,
    ) -> None:
        if config.auth_mode not in {"bearer", "none"}:
            raise RemoteTransportError("认证模式无效")
        if config.auth_mode == "bearer" and not config.api_key:
            raise RemoteTransportError("远端服务缺少 api_key")
        if config.timeout <= 0 or config.timeout > 600 or not 0 <= config.request_retries <= 5:
            raise RemoteTransportError("远端请求配置无效")
        self.config = config
        self._base_url = validated_base_url(config)
        self._http_transport = transport
        self._client_factory = client_factory
        self._sleep = sleep
        self._clock = clock
        self._jitter = jitter

    @property
    def endpoint(self) -> str:
        return f"{self._base_url}/chat/completions"

    def _headers(self, headers: Mapping[str, str] | None) -> dict[str, str]:
        result = {
            key: value
            for key, value in dict(headers or {}).items()
            if key.casefold() != "authorization"
        }
        if self.config.auth_mode == "bearer":
            result["Authorization"] = f"Bearer {self.config.api_key}"
        return result

    def _new_client(self) -> httpx.Client:
        return self._client_factory(transport=self._http_transport, follow_redirects=False)

    def _backoff(self, attempt: int, retry_after: str | None = None) -> float:
        server_delay = _retry_after_seconds(retry_after, self._clock)
        if server_delay is not None:
            return server_delay
        # Capped jitter keeps retries from synchronizing while tests can inject 0.
        return min(60.0, 0.5 * (2**attempt) + min(0.1, max(0.0, self._jitter()) * 0.1))

    def post_chat_completion(
        self,
        payload: Mapping[str, Any],
        *,
        timeout: float | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        effective_timeout = self.config.timeout if timeout is None else timeout
        if effective_timeout <= 0:
            raise RemoteTransportError("远端请求配置无效")
        request_headers = self._headers(headers)
        for attempt in range(self.config.request_retries + 1):
            try:
                with self._new_client() as client:
                    response = client.post(self.endpoint, headers=request_headers, json=dict(payload), timeout=effective_timeout)
            except (httpx.ConnectError, httpx.ConnectTimeout):
                if attempt < self.config.request_retries:
                    self._sleep(self._backoff(attempt))
                    continue
                raise RemoteTransportError("远端服务连接失败") from None
            except (httpx.ReadTimeout, httpx.WriteTimeout):
                raise RemoteTransportError("远端服务请求超时") from None
            except httpx.HTTPError:
                raise RemoteTransportError("远端服务请求失败") from None

            if 300 <= response.status_code < 400:
                raise RemoteTransportError("远端服务拒绝重定向")
            if response.status_code in {429, 500, 502, 503, 504}:
                if attempt < self.config.request_retries:
                    self._sleep(self._backoff(attempt, response.headers.get("Retry-After")))
                    continue
                raise RemoteTransportError(f"远端服务请求失败（HTTP {response.status_code}）")
            if response.status_code >= 400:
                raise RemoteTransportError(f"远端服务请求失败（HTTP {response.status_code}）")
            try:
                data = response.json()
            except ValueError:
                raise RemoteTransportError("远端服务返回了无效 JSON") from None
            if not isinstance(data, dict):
                raise RemoteTransportError("远端服务返回结构无效")
            return data
        raise AssertionError("unreachable")

    def probe_chat_completion(self) -> dict[str, Any]:
        """Run a small non-streaming request for callers that need a connection probe."""

        return self.post_chat_completion(
            {
                "model": self.config.model,
                "messages": [{"role": "user", "content": "Reply with OK."}],
                "max_tokens": 1,
                "stream": False,
            }
        )
