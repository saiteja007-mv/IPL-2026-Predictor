"""Request-size limits: field caps (422, R19 shape) and a body-size cap (413)."""
import json

from api.bodylimit import MAX_BODY_BYTES
from api.tests.test_history import AUTH, BODY as HISTORY_BODY
from api.tests.test_predict import BODY


def _detail(r):
    d = r.json()["detail"]
    assert isinstance(d, list) and set(d[0]) == {"field", "message"}
    return d


def test_predict_rejects_xi_over_11_names(client):
    r = client.post("/predict", json={**BODY, "team1_xi": [f"p{i}" for i in range(12)]})
    assert r.status_code == 422
    assert _detail(r)[0]["field"] == "team1_xi"


def test_predict_rejects_long_strings(client):
    r = client.post("/predict", json={**BODY, "venue_key": "x" * 500})
    assert r.status_code == 422 and _detail(r)[0]["field"] == "venue_key"
    r = client.post("/predict", json={**BODY, "team1_impact": "x" * 500})
    assert r.status_code == 422 and _detail(r)[0]["field"] == "team1_impact"


def test_recommend_impact_rejects_huge_xi(client):
    r = client.post("/recommend-impact", json={"team": "MI", "xi": ["p"] * 100, "bats_first": True})
    assert r.status_code == 422 and _detail(r)[0]["field"] == "xi"


def test_oversized_content_length_is_413_before_parsing(client):
    body = json.dumps({**BODY, "team1_xi": ["p" * 70] * 1000}).encode()
    assert len(body) > MAX_BODY_BYTES
    r = client.post("/predict", content=body, headers={"Content-Type": "application/json"})
    assert r.status_code == 413
    assert _detail(r)[0]["field"] == "body"


def test_413_carries_cors_headers(client):
    r = client.post("/predict", content=b"x" * (MAX_BODY_BYTES + 1),
                    headers={"Origin": "http://localhost:3000", "Content-Type": "application/json"})
    assert r.status_code == 413
    assert r.headers["access-control-allow-origin"] == "http://localhost:3000"


def test_chunked_body_over_cap_is_413(client):
    def chunks():
        for _ in range(5):
            yield b"x" * (MAX_BODY_BYTES // 2)

    r = client.post("/predict", content=chunks(), headers={"Content-Type": "application/json"})
    assert r.status_code == 413


def test_normal_body_still_passes(client):
    assert client.post("/predict", json=BODY).status_code == 200


def test_history_oversized_body_is_413(client_with_supabase):
    c = client_with_supabase()
    r = c.post("/history", content=b"x" * (MAX_BODY_BYTES + 1), headers={**AUTH, "Content-Type": "application/json"})
    assert r.status_code == 413


def test_history_unknown_venue_uses_the_422_shape(client_with_supabase):
    c = client_with_supabase()
    r = c.post("/history", json={**HISTORY_BODY, "venue_key": "nowhere"}, headers=AUTH)
    assert r.status_code == 422
    assert _detail(r)[0]["field"] == "venue_key"
