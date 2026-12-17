import json
from pathlib import Path

EXPECTED = json.loads((Path(__file__).resolve().parents[2] / "tests" / "parity" / "expected.json").read_text())


def test_points_table_matches_parity(client):
    r = client.get("/points-table")
    assert r.status_code == 200
    body = r.json()
    assert body["season"] == 2026
    assert body["rows"] == EXPECTED["points_table"]
