from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class CreateTaskRequest(BaseModel):
    file_path: str = ""
    input_path: str = ""
    upload_id: str | None = None
    input_type: Literal["video", "audio", "subtitle"] = "video"
    kind: Literal["video", "audio", "subtitle", "batch"] = "video"
    source_lang: str | None = None
    source_language: str | None = None
    target_language: str = "zh"
    asr_preset: str | None = None
    asr_engine: str | None = None
    asr_model: str | None = None
    translation_profile: str | None = None
    fallback_chain: list[str] | None = None
    workflow_mode: Literal["basic", "advanced"] | None = None
    content_profile: Literal["general", "jav"] = "general"
    glossary: dict[str, str] = Field(default_factory=dict)
    output_dir: str | None = None

    def model_post_init(self, __context) -> None:
        if not self.file_path and self.input_path:
            self.file_path = self.input_path
        if self.kind in {"video", "subtitle"}:
            self.input_type = self.kind
        if self.source_language and not self.source_lang:
            self.source_lang = self.source_language


class LocalPathBrowseRequest(BaseModel):
    path: str | None = None


class LocalPathEntry(BaseModel):
    name: str
    path: str
    is_dir: bool
    size: int | None = None


class LocalPathBrowseResponse(BaseModel):
    current_path: str
    parent_path: str | None = None
    roots: list[str] = Field(default_factory=list)
    entries: list[LocalPathEntry] = Field(default_factory=list)
    truncated: bool = False


class TaskResponse(BaseModel):
    task_id: str
    upload_id: str | None = None
    file_path: str
    input_type: str
    status: str
    stage: str
    failed_stage: str | None = None
    retry_stage: str | None = None
    can_retry: bool = False
    progress: dict[str, Any]
    error: str | None = None
    result: dict[str, Any] | None = None
    output_dir: str | None = None
    target_language: str = "zh"
    translation_profile: str | None = None
    fallback_chain: list[str] = Field(default_factory=list)
    # Frontend-compatible aliases are included in every task snapshot.
    id: str | None = None
    name: str | None = None
    input_path: str | None = None
    overall_progress: int | None = None
    stage_progress: int | None = None
    stage_detail: str | None = None
    total_segments: int | None = None
    translated_count: int | None = None
    processed_seconds: float | None = None
    duration_seconds: float | None = None
    message: str | None = None
    output_path: str | None = None
    created_at: float | None = None
    warnings: list[str] = Field(default_factory=list)
    processing_summary: dict[str, Any] = Field(default_factory=dict)
    artifacts: list[dict[str, Any]] = Field(default_factory=list)
    selected_asr_model: str | None = None
    selected_translation_model: str | None = None
    workflow_mode: Literal["basic", "advanced"] | None = None
    content_profile: Literal["general", "jav"] = "general"


class CreateBatchRequest(BaseModel):
    directory_path: str
    content_profile: Literal["general", "jav"] = "general"


class BatchResponse(BaseModel):
    batch_id: str
    directory: str
    status: str
    total: int
    completed: int
    child_task_ids: list[str]
    error: str | None = None
    content_profile: Literal["general", "jav"] = "general"


class ConfigPatch(BaseModel):
    config: dict[str, Any]


class ProfileRequest(BaseModel):
    profile: dict[str, Any]


class ChainRequest(BaseModel):
    chain: list[str]


class TestLLMRequest(BaseModel):
    profile: dict[str, Any] | None = None
    text: str = "测试连接"


class ConnectionTestRequest(BaseModel):
    acknowledge_cost: bool = False


CredentialAction = Literal["keep", "replace", "clear"]


class TranslationServiceUpsertRequest(BaseModel):
    """Explicit credential semantics prevent masked UI values changing a key."""

    profile: dict[str, Any]
    api_key: str | None = None
    credential_action: CredentialAction
    make_primary: bool = False

    @model_validator(mode="after")
    def validate_credential_action(self) -> "TranslationServiceUpsertRequest":
        env_name = str(self.profile.get("api_key_env") or "").strip()
        if self.credential_action == "replace" and not (str(self.api_key or "").strip() or env_name):
            raise ValueError("credential_action=replace 必须提供 API Key 或环境变量名")
        return self


class TranslationServiceTestRequest(BaseModel):
    profile: dict[str, Any]
    service_id: str | None = None
    api_key: str | None = None
    credential_action: CredentialAction
    acknowledge_cost: bool = False

    @model_validator(mode="after")
    def validate_credential_action(self) -> "TranslationServiceTestRequest":
        env_name = str(self.profile.get("api_key_env") or "").strip()
        if self.credential_action == "replace" and not (str(self.api_key or "").strip() or env_name):
            raise ValueError("credential_action=replace 必须提供 API Key 或环境变量名")
        return self


class TranslationServicesChainRequest(BaseModel):
    # ``chain`` is accepted for callers that already use the legacy shape.
    chain: list[str] | None = None
    primary_service: str | None = None
    fallback_chain: list[str] = Field(default_factory=list)

    def resolved_chain(self) -> list[str]:
        if self.chain is not None:
            return list(self.chain)
        return [item for item in [self.primary_service, *self.fallback_chain] if item]
