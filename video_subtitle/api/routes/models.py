from __future__ import annotations

from fastapi import APIRouter, HTTPException

from video_subtitle.api.deps import get_state
from video_subtitle.infra.model_assets import check_all_model_assets

router = APIRouter()


@router.get("/models")
def list_models() -> list[dict]:
    model_dir = get_state().config.model_dir()
    return [
        {
            "key": item.name,
            "label": item.details.get("label", item.name),
            "path": str(item.path),
            "available": item.available,
            "detail": "OK" if item.available else "缺少: " + ", ".join(item.missing_files),
            "provider": item.provider,
        }
        for item in check_all_model_assets(model_dir)
    ]


@router.delete("/models/{name}")
def delete_model(name: str) -> dict:
    # 模型目录由用户提供，本应用默认只读，不通过 API 删除模型。
    raise HTTPException(status_code=403, detail="模型目录为只读资源，不允许通过 API 删除。")
