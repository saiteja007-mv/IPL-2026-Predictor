from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from ipl_core.artifacts import Bundle

from .bodylimit import BodyLimit
from .deps import get_bundle
from .ratelimit import RateLimiter
from .routes_catalog import router as catalog_router
from .routes_history import router as history_router
from .routes_points import router as points_router
from .routes_predict import router as predict_router
from .settings import Settings
from .store import ArtifactStore
from .supabase import SupabaseClient
from .validation import register_error_handlers


def _rss_mb() -> float | None:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024, 1)
    except OSError:
        pass
    return None


def create_app(settings: Settings | None = None, supabase_transport=None) -> FastAPI:
    settings = settings or Settings()
    app = FastAPI(title="IPL predictor API")
    app.state.settings = settings
    app.state.store = ArtifactStore(settings.data_root)
    app.state.limiter = RateLimiter(settings.rate_limit_per_min)
    app.state.supabase = (
        SupabaseClient(settings.supabase_url, settings.supabase_anon_key, supabase_transport)
        if settings.supabase_url
        else None
    )
    register_error_handlers(app)
    app.add_middleware(BodyLimit)  # inside CORS, so the 413 still carries CORS headers
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.web_origins,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Authorization", "Content-Type"],
    )

    app.include_router(catalog_router)
    app.include_router(predict_router)
    app.include_router(points_router)
    app.include_router(history_router)

    @app.get("/health")
    def health(request: Request, bundle: Bundle = Depends(get_bundle)):
        store = request.app.state.store
        return {
            "model_hash": store.hash,
            "loaded_at": store.loaded_at.isoformat(),
            "latest_match_date": bundle.latest_match_date.isoformat(),
            "rss_mb": _rss_mb(),
        }

    return app


app = create_app()
