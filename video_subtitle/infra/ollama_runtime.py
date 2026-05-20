"""Ollama 本地运行时辅助。

该模块只负责确认服务与模型可用；是否启用 Ollama 仍由配置和 fallback 链决定。
"""

from __future__ import annotations

import shutil
import subprocess
import time
from dataclasses import dataclass

import httpx

from .errors import ProviderUnavailableError


@dataclass(frozen=True)
class OllamaRuntimeOptions:
    base_url: str = "http://127.0.0.1:11434"
    startup_timeout_seconds: float = 15.0
    request_timeout_seconds: float = 10.0
    auto_start: bool = True
    auto_pull: bool = False


def _normalize_base_url(base_url: str) -> str:
    return base_url.rstrip("/")


def is_ollama_alive(base_url: str, *, timeout: float = 3.0) -> bool:
    try:
        response = httpx.get(f"{_normalize_base_url(base_url)}/api/tags", timeout=timeout)
        return response.status_code == 200
    except httpx.HTTPError:
        return False


def start_ollama_server(options: OllamaRuntimeOptions) -> subprocess.Popen[bytes]:
    exe = shutil.which("ollama")
    if not exe:
        raise ProviderUnavailableError("未找到 ollama 命令，请先安装 Ollama 或关闭该 fallback")
    # Windows 下隐藏窗口启动由调用方/打包层决定；这里保持最小副作用。
    return subprocess.Popen(
        [exe, "serve"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def ensure_ollama_server(options: OllamaRuntimeOptions) -> None:
    base_url = _normalize_base_url(options.base_url)
    if is_ollama_alive(base_url, timeout=options.request_timeout_seconds):
        return
    if not options.auto_start:
        raise ProviderUnavailableError(f"Ollama 服务不可用：{base_url}")

    start_ollama_server(options)
    deadline = time.monotonic() + options.startup_timeout_seconds
    while time.monotonic() < deadline:
        if is_ollama_alive(base_url, timeout=2.0):
            return
        time.sleep(0.5)
    raise ProviderUnavailableError(f"Ollama 服务启动超时：{base_url}")


def list_ollama_models(base_url: str, *, timeout: float = 10.0) -> set[str]:
    try:
        response = httpx.get(f"{_normalize_base_url(base_url)}/api/tags", timeout=timeout)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise ProviderUnavailableError(f"无法读取 Ollama 模型列表：{exc}") from exc
    data = response.json()
    return {item.get("name", "") for item in data.get("models", []) if item.get("name")}


def ensure_ollama_model(model: str, options: OllamaRuntimeOptions) -> None:
    ensure_ollama_server(options)
    base_url = _normalize_base_url(options.base_url)
    available = list_ollama_models(base_url, timeout=options.request_timeout_seconds)
    if model in available:
        return
    # Ollama tags 可能返回带 latest 的名字，这里允许基础名匹配。
    base_name = model.split(":")[0]
    if any(item.split(":")[0] == base_name for item in available):
        return
    if not options.auto_pull:
        raise ProviderUnavailableError(f"Ollama 模型不存在：{model}；已安装：{sorted(available)}")
    exe = shutil.which("ollama")
    if not exe:
        raise ProviderUnavailableError("未找到 ollama 命令，无法自动拉取模型")
    completed = subprocess.run(
        [exe, "pull", model],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if completed.returncode != 0:
        raise ProviderUnavailableError(f"Ollama 模型拉取失败：{completed.stderr.strip()}")
