from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from api.settings import Settings
from ipl_core.artifacts import load_bundle

FIX = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "parity"


@pytest.fixture
def client():
    return TestClient(create_app(Settings(data_root=FIX, web_origins=["http://localhost:3000"])))


@pytest.fixture(scope="session")
def bundle():
    return load_bundle(FIX)


@pytest.fixture
def client_with_supabase():
    """Factory: app whose Supabase client talks to an httpx.MockTransport."""
    import httpx

    def make(user_status=200, rows=None, rows_status=200, handler=None):
        def route(request: httpx.Request) -> httpx.Response:
            if handler is not None:
                resp = handler(request)
                if resp is not None:
                    return resp
            if request.url.path == "/auth/v1/user":
                if user_status != 200:
                    return httpx.Response(user_status, json={"msg": "x"})
                return httpx.Response(200, json={"id": "user-123"})
            if request.url.path == "/rest/v1/predictions" and request.method == "GET":
                return httpx.Response(rows_status, json=rows or [])
            return httpx.Response(404)

        settings = Settings(
            data_root=FIX, web_origins=["http://localhost:3000"],
            supabase_url="https://example.supabase.co", supabase_anon_key="test-anon-key",
        )
        return TestClient(create_app(settings, supabase_transport=httpx.MockTransport(route)))

    return make
