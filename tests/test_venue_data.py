import gzip
import json
import math
from pathlib import Path

from ipl_core.venues import VENUE_TABLE

KEYS = set(VENUE_TABLE)
VENUES_DIR = Path("web/public/venues")


def _ring_geom(lat0: float, lon0: float, radius_m: float, sides: int = 24) -> list[dict]:
    kx = math.cos(math.radians(lat0)) * 111320.0
    kz = 110540.0
    pts = []
    for i in range(sides + 1):
        ang = 2 * math.pi * (i % sides) / sides
        pts.append({
            "lat": lat0 - (radius_m * math.sin(ang)) / kz,
            "lon": lon0 + (radius_m * math.cos(ang)) / kx,
        })
    return pts


def test_one_file_per_venue():
    assert {p.stem for p in VENUES_DIR.glob("*.json")} == KEYS


def test_profiles_are_sane():
    for k in KEYS:
        d = json.loads((VENUES_DIR / f"{k}.json").read_text(encoding="utf-8"))
        assert len(d["prof"]["field"]) == len(d["prof"]["outer"]) == 180
        assert all(o >= f + 12 for f, o in zip(d["prof"]["field"], d["prof"]["outer"]))


def test_gzipped_size_under_150kb():
    assert all(
        len(gzip.compress((VENUES_DIR / f"{k}.json").read_bytes())) < 150_000
        for k in KEYS
    )


def test_oversized_outline_falls_back_to_estimate():
    from tools.venues.build_venue import build

    lat0, lon0 = 28.6377, 77.2431
    synthetic = {
        "elements": [
            {
                "type": "way",
                "id": 1001,
                "tags": {"leisure": "pitch", "sport": "cricket"},
                "geometry": _ring_geom(lat0, lon0, 70.0),
            },
            {
                "type": "way",
                "id": 2002,
                "tags": {"building": "stadium"},
                "geometry": _ring_geom(lat0, lon0, 210.0),
            },
        ]
    }
    out = build(synthetic, lat0, lon0)
    assert "outline too big, estimated" in out["src"]["notes"]
    assert len(out["prof"]["field"]) == len(out["prof"]["outer"]) == 180
    assert all(o >= f + 12 for f, o in zip(out["prof"]["field"], out["prof"]["outer"]))
