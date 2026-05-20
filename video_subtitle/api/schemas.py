from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class CreateTaskRequest(BaseModel):
    file_path: str = ""
    input_path: str = ""
    input_type: Literal["video", "audio", "subtitle"] = "video"
    kind: Literal["video", "audio", "subtitle", "batch"] = "video"
    source_lang: str | None = None
    source_language: str | None = None
    target_language: str = "zh"
    asr_preset: str | None = None
    asr_engine: str | None = None
    asr_model: str | None = None
    translation_profile: str | None = None
    fallback_chain: list[str] = Field(default_factory=list)
    glossary: dict[str, str] = Field(default_factory=dict)

    def model_post_init(self, __context) -> None:
        if not self.file_path and self.input_path:
            self.file_path = self.input_path
        if self.kind in {"video", "subtitle"}:
            self.input_type = self.kind
        if self.source_language and not self.source_lang:
            self.source_lang = self.source_language


class TaskResponse(BaseModel):
    task_id: str
    file_path: str
    input_type: str
    status: str
    stage: str
    progress: dict[str, Any]
    error: str | None = None
    result: dict[str, Any] | None = None


class CreateBatchRequest(BaseModel):
    directory_path: str


class BatchResponse(BaseModel):
    batch_id: str
    directory: str
    status: str
    total: int
    completed: int
    child_task_ids: list[str]
    error: str | None = None


class ConfigPatch(BaseModel):
    config: dict[str, Any]


class ProfileRequest(BaseModel):
    profile: dict[str, Any]


class ChainRequest(BaseModel):
    chain: list[str]


class TestLLMRequest(BaseModel):
    profile: dict[str, Any] | None = None
    text: str = "测试连接"
