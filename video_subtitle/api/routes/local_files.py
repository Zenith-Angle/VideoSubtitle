from __future__ import annotations

from fastapi import APIRouter, HTTPException

from video_subtitle.api.schemas import LocalPathBrowseRequest, LocalPathBrowseResponse
from video_subtitle.services.local_path_service import LocalPathBrowseError, browse_local_paths


router = APIRouter()


@router.post("/local-paths/browse", response_model=LocalPathBrowseResponse)
def browse_local_path(request: LocalPathBrowseRequest) -> LocalPathBrowseResponse:
    try:
        listing = browse_local_paths(request.path)
    except LocalPathBrowseError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return LocalPathBrowseResponse.model_validate(listing)
