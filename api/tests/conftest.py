from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from api.settings import Settings

FIX = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "parity"


@pytest.fixture
def client():
    return TestClient(create_app(Settings(data_root=FIX, web_origins=["http://localhost:3000"])))
