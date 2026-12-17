from pathlib import Path

from fastapi.testclient import TestClient

from api.main import create_app
from api.ratelimit import RateLimiter
from api.settings import Settings

FIX = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "parity"


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_rate_limit_returns_429_after_limit():
    clock = Clock()
    rl = RateLimiter(per_minute=120, clock=clock)
    assert all(rl.allow("1.2.3.4") for _ in range(120)) and not rl.allow("1.2.3.4")
    assert rl.allow("5.6.7.8")                       # other callers are unaffected
    clock.t += 0.5                                   # 120/min refills one token per 0.5 s
    assert rl.allow("1.2.3.4") and not rl.allow("1.2.3.4")
    assert rl.retry_after("1.2.3.4") == 1


def test_idle_full_buckets_are_pruned():
    clock = Clock()
    rl = RateLimiter(per_minute=60, clock=clock)
    for i in range(2047):
        rl.allow(f"10.0.{i // 256}.{i % 256}")
    clock.t += 120
    rl.allow("9.9.9.9")
    assert len(rl._buckets) < 50


def test_endpoint_429_with_retry_after_keyed_by_cf_header():
    app = create_app(Settings(data_root=FIX, web_origins=["http://localhost:3000"], rate_limit_per_min=2))
    c = TestClient(app)
    body = {"team": "NOPE", "xi": [], "bats_first": True}
    hdr = {"CF-Connecting-IP": "203.0.113.7"}
    assert c.post("/recommend-impact", json=body, headers=hdr).status_code == 422
    assert c.post("/recommend-impact", json=body, headers=hdr).status_code == 422
    r = c.post("/recommend-impact", json=body, headers=hdr)
    assert r.status_code == 429 and int(r.headers["Retry-After"]) >= 1
    assert c.post("/recommend-impact", json=body, headers={"CF-Connecting-IP": "203.0.113.8"}).status_code == 422
