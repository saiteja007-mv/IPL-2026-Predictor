import subprocess
import sys

from api.tests.conftest import FIX
from ipl_core.artifacts import bundle_file_hash


def test_health_reports_fixture_hash(client):
    body = client.get("/health").json()
    assert body["model_hash"] == bundle_file_hash(FIX)
    assert body["loaded_at"] and body["latest_match_date"]
    assert "rss_mb" in body


def test_cors_only_allows_configured_origins(client):
    r = client.options("/health", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "GET"})
    assert "access-control-allow-origin" not in r.headers
    ok = client.options("/health", headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "GET"})
    assert ok.headers["access-control-allow-origin"] == "http://localhost:3000"


def test_api_does_not_import_streamlit():
    code = "import api.main, sys; assert 'streamlit' not in sys.modules and 'matplotlib' not in sys.modules"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
