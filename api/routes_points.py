from functools import lru_cache

from fastapi import APIRouter, Depends, Request

from ipl_core.artifacts import Bundle
from ipl_core.points_table import build_points_table

from .deps import get_bundle

router = APIRouter()


def _plain(v):
    return v.item() if hasattr(v, "item") else v


@router.get("/points-table")
def points_table(request: Request, bundle: Bundle = Depends(get_bundle)):
    cache = request.app.state.__dict__.setdefault("points_cache", {})
    if bundle.hash not in cache:
        df = build_points_table(request.app.state.settings.data_root)
        rows = [{k: _plain(v) for k, v in rec.items()} for rec in df.to_dict("records")]
        cache.clear()
        cache[bundle.hash] = rows
    return {"season": 2026, "rows": cache[bundle.hash]}
