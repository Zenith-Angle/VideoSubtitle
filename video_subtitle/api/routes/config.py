from __future__ import annotations

import copy
import os
from time import perf_counter

from fastapi import APIRouter, HTTPException

from video_subtitle.api.deps import get_state
from video_subtitle.api.schemas import (
    ChainRequest,
    ConnectionTestRequest,
    ProfileRequest,
    TestLLMRequest,
    TranslationServicesChainRequest,
    TranslationServiceTestRequest,
    TranslationServiceUpsertRequest,
)
from video_subtitle.infra.model_assets import asr_config_for_preset
from video_subtitle.infra.remote_transport import (
    RemoteTransport,
    RemoteTransportConfig,
    RemoteTransportError,
    validated_base_url,
)

router = APIRouter()
API_KEY_MASK = "********"
PUBLIC_PROFILE_FIELDS = (
    "display_name",
    "provider",
    "api",
    "model_id",
    "model_name",
    "base_url",
    "auth_mode",
    "api_key_env",
    "allow_insecure_http",
    "request_retries",
    "max_cues_per_request",
    "max_request_chars",
    "max_output_tokens",
    "region",
    "thinking",
    "reasoning_effort",
    "prompt_format",
    "temperature",
    "top_p",
    "think",
    "timeout",
    "system_prompt",
)
SENSITIVE_FIELD_NAMES = {"api_key", "apikey", "authorization", "password", "secret", "token"}


@router.get("/config")
def get_config() -> dict:
    return to_frontend_config(get_state().config.get())


@router.put("/config")
def update_config(request: dict) -> dict:
    payload = request.get("config", request)
    manager = get_state().config
    try:
        return to_frontend_config(manager.update(from_frontend_config(payload, manager.get())))
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


@router.put("/config/global")
def update_global_config(request: dict) -> dict:
    """Update non-routing application settings without touching saved services."""

    payload = request.get("config", request)
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="全局配置必须是对象")
    allowed = {"workflow", "paths", "asr", "translation"}
    unknown = set(payload) - allowed
    if unknown:
        raise HTTPException(status_code=400, detail="全局配置不允许修改服务或翻译链")
    sanitized: dict = {}
    for key in allowed:
        value = payload.get(key)
        if value is None:
            continue
        if not isinstance(value, dict):
            raise HTTPException(status_code=400, detail=f"{key} 必须是对象")
        sanitized[key] = copy.deepcopy(value)
    translation = sanitized.get("translation", {})
    forbidden_translation = {"primary_profile", "fallback_chain", "translation_profile"} & set(translation)
    if forbidden_translation:
        raise HTTPException(status_code=400, detail="全局配置不允许修改翻译服务或链")
    if "source_language" in translation:
        sanitized.setdefault("asr", {})["language"] = translation["source_language"]
    manager = get_state().config
    try:
        return to_frontend_config(manager.update(sanitized))
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


@router.get("/config/file")
def config_file() -> dict:
    cfg = get_state().config
    return {"path": str(cfg.paths.config_file), "exists": cfg.paths.config_file.exists()}


@router.post("/config/import")
def import_config(request: dict) -> dict:
    payload = request.get("config", request)
    manager = get_state().config
    try:
        return to_frontend_config(manager.update(from_frontend_config(payload, manager.get())))
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


@router.post("/config/export")
def export_config() -> dict:
    return to_frontend_config(get_state().config.get())


@router.get("/config/llm/profiles")
def llm_profiles() -> dict:
    public = to_frontend_config(get_state().config.get())
    return {item["id"]: item for item in public["llm_profiles"]}


@router.put("/config/llm/profiles/{name}")
def upsert_profile(name: str, request: ProfileRequest) -> dict:
    manager = get_state().config
    profile = _profile_from_request(dict(request.profile), manager.llm_profiles().get(name, {}))
    existing = manager.llm_profiles().get(name, {})
    profile = {**existing, **profile}
    try:
        return to_frontend_config(manager.upsert_profile(name, profile))
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


@router.delete("/config/llm/profiles/{name}")
def delete_profile(name: str) -> dict:
    deleted = get_state().config.delete_profile(name)
    if not deleted:
        raise HTTPException(status_code=404, detail="Profile 不存在")
    return {"deleted": True}


@router.get("/config/llm/chain")
def get_chain() -> dict:
    return {"chain": get_state().config.fallback_chain()}


@router.put("/config/llm/chain")
def set_chain(request: ChainRequest) -> dict:
    try:
        get_state().config.set_fallback_chain(request.chain)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    return {"chain": get_state().config.fallback_chain()}


@router.put("/config/llm/services/chain")
def set_translation_services_chain(request: TranslationServicesChainRequest) -> dict:
    manager = get_state().config
    try:
        cfg = manager.set_fallback_chain(request.resolved_chain())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=_safe_error_message(exc)) from None
    return translation_services_state(cfg)


@router.put("/config/llm/services/{name}")
def upsert_translation_service(name: str, request: TranslationServiceUpsertRequest) -> dict:
    manager = get_state().config
    try:
        profile = _service_profile_from_request(
            request.profile,
            manager.llm_profiles().get(name),
            request.credential_action,
            request.api_key,
        )
        cfg = manager.upsert_translation_service(name, profile, request.make_primary)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=_safe_error_message(exc)) from None
    return translation_services_state(cfg)


@router.delete("/config/llm/services/{name}")
def delete_translation_service(name: str) -> dict:
    manager = get_state().config
    if not manager.delete_profile(name):
        raise HTTPException(status_code=404, detail="服务不存在或不可删除")
    return translation_services_state(manager.get())


@router.post("/config/llm/services/test")
def test_translation_service(request: TranslationServiceTestRequest) -> dict:
    manager = get_state().config
    try:
        existing = manager.llm_profiles().get(request.service_id) if request.service_id else None
        profile = _service_profile_from_request(
            request.profile,
            existing,
            request.credential_action,
            request.api_key,
        )
    except (TypeError, ValueError) as exc:
        return _probe_error_result(str(exc), request.acknowledge_cost)
    return _probe_translation_service(profile, request.acknowledge_cost)


@router.post("/config/llm/test")
def test_llm(request: TestLLMRequest) -> dict:
    return {
        "ok": False,
        "validation": "format_only",
        "message": "配置格式可用，但尚未连接 provider；真实连接会在任务运行时验证。",
        "text": request.text,
    }


@router.post("/config/llm/profiles/{name}/test")
def test_profile(name: str, request: ConnectionTestRequest = ConnectionTestRequest()) -> dict:
    profiles = get_state().config.llm_profiles()
    if name not in profiles:
        raise HTTPException(status_code=404, detail="Profile 不存在")
    return _probe_translation_service(profiles[name], request.acknowledge_cost)


def translation_services_state(cfg: dict) -> dict:
    profiles = cfg.get("llm", {}).get("profiles", {})
    chain = list(cfg.get("llm", {}).get("fallback_chain", []) or [])
    timeout = cfg.get("llm", {}).get("timeout", 60)
    primary = chain[0] if chain else str(cfg.get("translation", {}).get("primary_profile") or "")
    return {
        "services": [_public_service(name, profile, chain, timeout) for name, profile in profiles.items()],
        "primary_service": primary,
        "fallback_chain": chain[1:] if chain else [],
    }


def _public_service(name: str, profile: dict, chain: list[str], timeout: int) -> dict:
    public = _public_profile_data(profile, timeout)
    return {
        **public,
        "id": name,
        # Keep the existing frontend profile shape while exposing unambiguous names.
        "name": str(profile.get("display_name") or name),
        "service_name": str(profile.get("display_name") or name),
        "display_name": str(profile.get("display_name") or name),
        "provider": public.get("provider", ""),
        "model_id": public.get("model_id", ""),
        "model": public.get("model_id", ""),
        # Legacy configs do not gain a persisted value; only their public view falls back.
        "model_name": str(profile.get("model_name") or public.get("model_id") or ""),
        "base_url": public.get("base_url", ""),
        "auth_mode": public.get("auth_mode", "bearer"),
        "api_key_configured": public.get("api_key_configured", False),
        "credential_source": public.get("credential_source", "none"),
        "enabled": name in chain,
    }


def _service_profile_from_request(
    requested: dict,
    existing: dict | None,
    credential_action: str,
    api_key: str | None,
) -> dict:
    if not isinstance(requested, dict):
        raise ValueError("profile 必须是对象")
    if credential_action == "keep" and existing is None:
        raise ValueError("新服务不能使用 credential_action=keep")
    if credential_action not in {"keep", "replace", "clear"}:
        raise ValueError("credential_action 无效")
    profile = {**copy.deepcopy(existing or {}), **{key: copy.deepcopy(value) for key, value in requested.items() if key in PUBLIC_PROFILE_FIELDS}}
    if credential_action == "replace":
        key = str(api_key or "").strip()
        env_name = str(profile.get("api_key_env") or "").strip()
        if key:
            profile["api_key"] = key
            profile["api_key_env"] = ""
        elif env_name:
            profile["api_key"] = ""
            profile["api_key_env"] = env_name
        else:
            raise ValueError("credential_action=replace 必须提供 API Key 或环境变量名")
    elif credential_action == "clear":
        profile["api_key"] = ""
        profile["api_key_env"] = ""
    if str(profile.get("auth_mode") or "bearer") == "none":
        profile["api_key"] = ""
        profile["api_key_env"] = ""
    return profile


def _probe_error_result(message: str, acknowledge_cost: bool) -> dict:
    return {
        "ok": False,
        "validation": "format_only" if not acknowledge_cost else "remote_completion",
        "message": _safe_error_message(message),
        "error_category": "validation",
        "latency_ms": None,
        "provider": "",
        "model": "",
        "request_sent": False,
        "cost_risk": True,
    }


def _probe_translation_service(profile: dict, acknowledge_cost: bool) -> dict:
    provider = str(profile.get("provider") or profile.get("api") or "")
    model = str(profile.get("model_id") or profile.get("model") or "").strip()
    if provider not in {"openai-compatible", "openai_compatible", "openai-completions"}:
        return _probe_error_result("该服务不支持远程连通测试", acknowledge_cost)
    if not model:
        return _probe_error_result("服务缺少模型 ID", acknowledge_cost)
    auth_mode = str(profile.get("auth_mode") or "bearer")
    env_name = str(profile.get("api_key_env") or "").strip()
    api_key = (
        ""
        if auth_mode == "none"
        else (os.environ.get(env_name, "") if env_name else str(profile.get("api_key") or ""))
    )
    try:
        transport = RemoteTransport(
            RemoteTransportConfig(
                base_url=str(profile.get("base_url") or ""),
                api_key=api_key,
                model=model,
                auth_mode=auth_mode,
                allow_insecure_http=bool(profile.get("allow_insecure_http", False)),
                timeout=float(profile.get("timeout", 60)),
                # A connection probe is deliberately limited to one billable request.
                request_retries=0,
            )
        )
    except (TypeError, ValueError, RemoteTransportError) as exc:
        return _probe_error_result(str(exc), acknowledge_cost)
    if not acknowledge_cost:
        return {
            "ok": False,
            "validation": "format_only",
            "message": "配置格式已通过；发送真实短探针前必须确认可能产生费用。",
            "error_category": None,
            "latency_ms": None,
            "provider": provider,
            "model": model,
            "request_sent": False,
            "cost_risk": True,
        }
    started_at = perf_counter()
    request_sent = False
    try:
        request_sent = True
        data = transport.probe_chat_completion()
        choices = data.get("choices")
        first = choices[0] if isinstance(choices, list) and choices else None
        message = first.get("message") if isinstance(first, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        reasoning_content = message.get("reasoning_content") if isinstance(message, dict) else None
        if not any(isinstance(value, str) and value.strip() for value in (content, reasoning_content)):
            raise RemoteTransportError("远端服务返回结构无效")
    except (TypeError, ValueError, RemoteTransportError) as exc:
        return {
            "ok": False,
            "validation": "remote_completion",
            "message": _safe_error_message(exc),
            "error_category": "remote",
            "latency_ms": round((perf_counter() - started_at) * 1000),
            "provider": provider,
            "model": model,
            "request_sent": request_sent,
            "cost_risk": True,
        }
    return {
        "ok": True,
        "validation": "remote_completion",
        "message": "远端模型连接成功。",
        "error_category": None,
        "latency_ms": round((perf_counter() - started_at) * 1000),
        "provider": provider,
        "model": model,
        "request_sent": True,
        "cost_risk": True,
    }


def _safe_error_message(exc: object) -> str:
    # The transport has its own redaction; route validation must not echo a submitted key.
    message = str(exc)
    return message.replace("api_key", "凭据")


@router.get("/config/asr/engines")
def asr_engines() -> dict:
    return get_state().config.asr_models()


def to_frontend_config(cfg: dict) -> dict:
    public_cfg = _redact_sensitive(copy.deepcopy(cfg))
    profiles = cfg.get("llm", {}).get("profiles", {})
    chain = cfg.get("llm", {}).get("fallback_chain", [])
    primary_profile = chain[0] if chain else cfg.get("translation", {}).get("primary_profile", "")
    fallback_chain = chain[1:] if chain else []
    llm_timeout = cfg.get("llm", {}).get("timeout", 60)
    llm_profiles = [_public_profile(name, profile, chain, llm_timeout) for name, profile in profiles.items()]
    return {
        **public_cfg,
        "llm": {
            **public_cfg.get("llm", {}),
            "profiles": {
                name: _public_profile_data(profile, llm_timeout)
                for name, profile in profiles.items()
            },
        },
        "backend_url": "http://127.0.0.1:18923",
        "paths": {
            **cfg.get("paths", {}),
            "output_dir": cfg.get("paths", {}).get("output_dir", ""),
        },
        "translation": {
            **cfg.get("translation", {}),
            "enabled": cfg.get("translation", {}).get("enabled", True),
            "source_language": cfg.get("asr", {}).get("language", "auto"),
            "target_language": cfg.get("translation", {}).get("target_language", "zh"),
            "primary_profile": primary_profile,
            "fallback_chain": fallback_chain,
        },
        "llm_profiles": llm_profiles,
    }


def from_frontend_config(cfg: dict, existing: dict | None = None) -> dict:
    normalized = copy.deepcopy(cfg)
    if "asr" in cfg:
        asr = dict(cfg["asr"])
        asr.update(asr_config_for_preset(asr.get("preset") or asr.get("asr_preset"), engine=asr.get("engine"), model=asr.get("model")))
        normalized["asr"] = asr
    if "llm_profiles" in cfg:
        profiles = {}
        existing_profiles = (existing or {}).get("llm", {}).get("profiles", {})
        llm_timeout = cfg.get("llm", {}).get("timeout", 60)
        for item in cfg.get("llm_profiles", []):
            existing_profile = existing_profiles.get(item["id"], {})
            profile = {
                "display_name": item.get("name", item["id"]),
                "provider": item.get("provider", ""),
                "api": item.get("api", item.get("provider", "")),
                "model_id": item.get("model", ""),
                "model_name": item.get("model_name", ""),
                "base_url": item.get("base_url", ""),
                "auth_mode": item.get("auth_mode", "bearer"),
                "api_key_env": item.get("api_key_env", ""),
                "allow_insecure_http": bool(item.get("allow_insecure_http", False)),
                "request_retries": int(item.get("request_retries", 2)),
                "max_cues_per_request": int(item.get("max_cues_per_request", 80)),
                "max_request_chars": int(item.get("max_request_chars", 48_000)),
                "max_output_tokens": int(item.get("max_output_tokens", 8_192)),
                "region": item.get("region", ""),
                "thinking": item.get("thinking", ""),
                "reasoning_effort": item.get("reasoning_effort", ""),
                "prompt_format": item.get("prompt_format", ""),
                "temperature": item.get("temperature"),
                "top_p": item.get("top_p"),
                "think": item.get("think"),
                "timeout": int(item.get("timeout", llm_timeout)),
                "system_prompt": item.get("system_prompt", ""),
            }
            profiles[item["id"]] = _profile_from_request({**profile, **({"api_key": item["api_key"]} if "api_key" in item else {})}, existing_profile)
        normalized.setdefault("llm", {})["profiles"] = profiles
    if "translation" in cfg:
        source_language = cfg["translation"].get("source_language")
        if source_language:
            normalized.setdefault("asr", {})["language"] = source_language
        primary_profile = cfg["translation"].get("primary_profile", "")
        fallback_chain = cfg["translation"].get("fallback_chain", [])
        # 后端执行链仍使用一个有序列表；前端将第一项显示为主翻译，其余项显示为 fallback。
        normalized.setdefault("llm", {})["fallback_chain"] = [
            item for item in [primary_profile, *fallback_chain] if item
        ]
    normalized.pop("backend_url", None)
    normalized.pop("llm_profiles", None)
    return normalized


def _profile_from_request(profile: dict, existing: dict) -> dict:
    normalized = {key: copy.deepcopy(value) for key, value in profile.items() if key in PUBLIC_PROFILE_FIELDS}
    if "api_key" not in profile or profile.get("api_key") == API_KEY_MASK:
        normalized["api_key"] = existing.get("api_key", "")
    else:
        submitted = profile.get("api_key")
        normalized["api_key"] = "" if submitted is None else str(submitted).strip()
    if normalized.get("auth_mode") == "none":
        normalized["api_key"] = ""
    return normalized


def _credential_state(profile: dict) -> tuple[bool, str]:
    env_name = str(profile.get("api_key_env") or "").strip()
    if env_name:
        return bool(os.environ.get(env_name)), "environment"
    if profile.get("api_key"):
        return True, "config"
    return False, "none"


def _public_profile_data(profile: dict, llm_timeout: int) -> dict:
    configured, source = _credential_state(profile)
    public = {key: copy.deepcopy(profile.get(key)) for key in PUBLIC_PROFILE_FIELDS if key in profile}
    public.update(
        {
            "provider": profile.get("provider", profile.get("api", "")),
            "api": profile.get("api", profile.get("provider", "")),
            "model_id": profile.get("model_id", ""),
            "model_name": profile.get("model_name") or profile.get("model_id", ""),
            "api_key_configured": configured,
            "credential_source": source,
            "timeout": int(profile.get("timeout", llm_timeout)),
        }
    )
    if "base_url" in public:
        try:
            public["base_url"] = validated_base_url(
                RemoteTransportConfig(
                    base_url=str(profile.get("base_url") or ""),
                    auth_mode=str(profile.get("auth_mode") or "bearer"),
                    allow_insecure_http=bool(profile.get("allow_insecure_http", False)),
                    timeout=float(profile.get("timeout", llm_timeout)),
                    request_retries=int(profile.get("request_retries", 2)),
                )
            )
        except (TypeError, ValueError, RemoteTransportError):
            public["base_url"] = ""
    return public


def _public_profile(name: str, profile: dict, chain: list, llm_timeout: int) -> dict:
    public = _public_profile_data(profile, llm_timeout)
    public.update(
        {
            "id": name,
            "name": str(profile.get("display_name") or name),
            "model": public.pop("model_id", ""),
            "enabled": name in chain,
        }
    )
    return public


def _redact_sensitive(value):
    if isinstance(value, dict):
        return {
            key: (API_KEY_MASK if key.lower() in SENSITIVE_FIELD_NAMES and item else "")
            if key.lower() in SENSITIVE_FIELD_NAMES
            else _redact_sensitive(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_redact_sensitive(item) for item in value]
    return value
