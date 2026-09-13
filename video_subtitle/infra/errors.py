"""Provider 层统一异常。

这些异常不会绑定 FastAPI 或 CLI，便于后端 service/API 层自行转换成
HTTP 响应、任务失败状态或前端可读日志。
"""

from __future__ import annotations


class ProviderError(RuntimeError):
    """provider 执行失败，但调用方可以继续尝试 fallback。"""


class ProviderUnavailableError(ProviderError):
    """依赖未安装、服务未启动或远端不可达。"""


class ModelAssetError(ProviderError):
    """本地模型资源不存在或结构不完整。"""


class TranslationInterrupted(ProviderError):
    """任务被暂停或取消时由上层中断检查回调抛出。"""


class AgentNeedsAttention(ProviderError):
    """Recoverable stop: durable work exists and must not be marked failed."""

    def __init__(self, summary: dict):
        self.summary = summary
        super().__init__(summary.get("message", "进度已保存，等待继续处理"))
