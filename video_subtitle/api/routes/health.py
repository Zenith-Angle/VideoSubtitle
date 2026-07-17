from __future__ import annotations

from fastapi import APIRouter

from video_subtitle import __version__

router = APIRouter()


@router.get("/api/health")
def health() -> dict[str, str]:
    # 前端连接徽标使用 online/offline；legacy_status 保留给旧桌面壳启动探针兼容。
    return {"status": "online", "legacy_status": "ok", "version": __version__}
