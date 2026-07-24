from __future__ import annotations

import copy
import os
from time import perf_counter

from fastapi import APIRouter, HTTPException

from video_subtitle.api.deps import get_state
from video_subtitle.api.schemas import ChainRequest, ConnectionTestRequest, ProfileRequest, TestLLMRequest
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
    "base_url",
    "auth_mode",
    "api_key_env",
    "allow_insecure_http",
    "request_retries",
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
    profile = profiles[name]
    provider = str(profile.get("provider") or profile.get("api") or "")
    if provider not in {"openai-compatible", "openai_compatible", "openai-completions"}:
        raise HTTPException(status_code=400, detail="该 Profile 不支持远程连通测试")
    model = str(profile.get("model_id") or profile.get("model") or "").strip()
    if not model:
        raise HTTPException(status_code=400, detail="Profile 缺少模型 ID")
    if not request.acknowledge_cost:
        return {
            "ok": False,
            "validation": "format_only",
            "message": "配置格式可检查；发送真实短探针前必须确认可能产生费用。",
            "name": name,
            "provider": provider,
            "model": model,
            "request_sent": False,
            "cost_risk": True,
        }

    env_name = str(profile.get("api_key_env") or "").strip()
    api_key = os.environ.get(env_name, "") if env_name else str(profile.get("api_key") or "")
    started_at = perf_counter()
    request_sent = False
    try:
        transport = RemoteTransport(
            RemoteTransportConfig(
                base_url=str(profile.get("base_url") or ""),
                api_key=api_key,
                model=model,
                auth_mode=str(profile.get("auth_mode") or "bearer"),
                allow_insecure_http=bool(profile.get("allow_insecure_http", False)),
                timeout=float(profile.get("timeout") or 60),
                # A connection probe is deliberately limited to one billable request.
                request_retries=0,
            )
        )
        request_sent = True
        data = transport.probe_chat_completion()
        choices = data.get("choices")
        first = choices[0] if isinstance(choices, list) and choices else None
        message = first.get("message") if isinstance(first, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise RemoteTransportError("远端服务返回结构无效")
    except (TypeError, ValueError, RemoteTransportError) as exc:
        return {
            "ok": False,
            "validation": "remote_completion",
            "message": str(exc),
            "name": name,
            "provider": provider,
            "model": model,
            "latency_ms": round((perf_counter() - started_at) * 1000),
            "request_sent": request_sent,
            "cost_risk": True,
        }
    return {
        "ok": True,
        "validation": "remote_completion",
        "message": "远端模型连接成功。",
        "name": name,
        "provider": provider,
        "model": model,
        "latency_ms": round((perf_counter() - started_at) * 1000),
        "request_sent": True,
        "cost_risk": True,
    }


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
                "base_url": item.get("base_url", ""),
                "auth_mode": item.get("auth_mode", "bearer"),
                "api_key_env": item.get("api_key_env", ""),
                "allow_insecure_http": bool(item.get("allow_insecure_http", False)),
                "request_retries": int(item.get("request_retries", 2)),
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
