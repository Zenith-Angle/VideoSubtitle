from __future__ import annotations

from fastapi import APIRouter, HTTPException

from video_subtitle.api.deps import get_state
from video_subtitle.api.schemas import ChainRequest, ProfileRequest, TestLLMRequest
from video_subtitle.infra.model_assets import asr_config_for_preset

router = APIRouter()


@router.get("/config")
def get_config() -> dict:
    return to_frontend_config(get_state().config.get())


@router.put("/config")
def update_config(request: dict) -> dict:
    payload = request.get("config", request)
    return to_frontend_config(get_state().config.update(from_frontend_config(payload)))


@router.get("/config/file")
def config_file() -> dict:
    cfg = get_state().config
    return {"path": str(cfg.paths.config_file), "exists": cfg.paths.config_file.exists()}


@router.post("/config/import")
def import_config(request: dict) -> dict:
    payload = request.get("config", request)
    return to_frontend_config(get_state().config.update(from_frontend_config(payload)))


@router.post("/config/export")
def export_config() -> dict:
    return to_frontend_config(get_state().config.get())


@router.get("/config/llm/profiles")
def llm_profiles() -> dict:
    return get_state().config.llm_profiles()


@router.put("/config/llm/profiles/{name}")
def upsert_profile(name: str, request: ProfileRequest) -> dict:
    return get_state().config.upsert_profile(name, request.profile)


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
    return get_state().config.set_fallback_chain(request.chain)


@router.post("/config/llm/test")
def test_llm(request: TestLLMRequest) -> dict:
    return {"ok": True, "message": "配置格式可用；真实连接会在任务运行时验证。", "text": request.text}


@router.post("/config/llm/profiles/{name}/test")
def test_profile(name: str) -> dict:
    profiles = get_state().config.llm_profiles()
    if name not in profiles:
        raise HTTPException(status_code=404, detail="Profile 不存在")
    return {"ok": True, "name": name, "provider": profiles[name].get("provider")}


@router.get("/config/llm/profiles/{name}/reveal")
def reveal_profile(name: str) -> dict:
    profiles = get_state().config.llm_profiles()
    if name not in profiles:
        raise HTTPException(status_code=404, detail="Profile 不存在")
    return {"name": name, "api_key": profiles[name].get("api_key", "")}


@router.get("/config/asr/engines")
def asr_engines() -> dict:
    return get_state().config.asr_models()


def to_frontend_config(cfg: dict) -> dict:
    profiles = cfg.get("llm", {}).get("profiles", {})
    chain = cfg.get("llm", {}).get("fallback_chain", [])
    primary_profile = chain[0] if chain else cfg.get("translation", {}).get("primary_profile", "")
    fallback_chain = chain[1:] if chain else []
    llm_timeout = cfg.get("llm", {}).get("timeout", 60)
    llm_profiles = [
        {
            "id": name,
            "name": name,
            "provider": profile.get("provider", profile.get("api", "")),
            "api": profile.get("api", profile.get("provider", "")),
            "model": profile.get("model_id", ""),
            "api_key": profile.get("api_key", ""),
            "base_url": profile.get("base_url", ""),
            "region": profile.get("region", ""),
            "thinking": profile.get("thinking", ""),
            "reasoning_effort": profile.get("reasoning_effort", ""),
            "timeout": int(profile.get("timeout", llm_timeout)),
            "system_prompt": profile.get("system_prompt", ""),
            "enabled": name in chain,
        }
        for name, profile in profiles.items()
    ]
    return {
        **cfg,
        "backend_url": "http://127.0.0.1:18923",
        "paths": {
            **cfg.get("paths", {}),
            "output_dir": cfg.get("paths", {}).get("output_dir", ""),
        },
        "translation": {
            **cfg.get("translation", {}),
            "enabled": cfg.get("translation", {}).get("enabled", True),
            "source_language": cfg.get("asr", {}).get("language", "auto"),
            "target_language": "zh",
            "primary_profile": primary_profile,
            "fallback_chain": fallback_chain,
        },
        "llm_profiles": llm_profiles,
    }


def from_frontend_config(cfg: dict) -> dict:
    normalized = dict(cfg)
    if "asr" in cfg:
        asr = dict(cfg["asr"])
        asr.update(asr_config_for_preset(asr.get("preset") or asr.get("asr_preset"), engine=asr.get("engine"), model=asr.get("model")))
        normalized["asr"] = asr
    if "llm_profiles" in cfg:
        profiles = {}
        llm_timeout = cfg.get("llm", {}).get("timeout", 60)
        for item in cfg.get("llm_profiles", []):
            profiles[item["id"]] = {
                "provider": item.get("provider", ""),
                "api": item.get("api", item.get("provider", "")),
                "model_id": item.get("model", ""),
                "api_key": item.get("api_key", ""),
                "base_url": item.get("base_url", ""),
                "region": item.get("region", ""),
                "thinking": item.get("thinking", ""),
                "reasoning_effort": item.get("reasoning_effort", ""),
                "timeout": int(item.get("timeout", llm_timeout)),
                "system_prompt": item.get("system_prompt", ""),
            }
        normalized.setdefault("llm", {})["profiles"] = profiles
    if "translation" in cfg:
        primary_profile = cfg["translation"].get("primary_profile", "")
        fallback_chain = cfg["translation"].get("fallback_chain", [])
        # 后端执行链仍使用一个有序列表；前端将第一项显示为主翻译，其余项显示为 fallback。
        normalized.setdefault("llm", {})["fallback_chain"] = [
            item for index, item in enumerate([primary_profile, *fallback_chain])
            if item and item not in [primary_profile, *fallback_chain][:index]
        ]
    normalized.pop("backend_url", None)
    normalized.pop("llm_profiles", None)
    return normalized
