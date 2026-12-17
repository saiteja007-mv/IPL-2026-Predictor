import io
import json
from datetime import timedelta

import httpx
import openpyxl

AUTH = {"Authorization": "Bearer test-token"}
BODY = {
    "team1": "MI", "team2": "CSK", "venue_key": "wankhede", "toss_winner": "MI", "toss_decision": "bat",
    "team1_xi": ["a"], "team2_xi": ["b"], "team1_impact": None, "team2_impact": None,
    "t1_prob": 0.6, "t2_prob": 0.4, "predicted_winner": "MI",
}


def _row(created_at, **kw):
    row = {
        "id": 1, "user_id": "user-123", "created_at": created_at, "team1": "MI", "team2": "CSK",
        "venue": "Wankhede Stadium", "toss_winner": "MI", "toss_decision": "bat",
        "team1_xi": ["a", "b"], "team2_xi": ["c"], "team1_impact": None, "team2_impact": None,
        "predicted_winner": "MI", "t1_prob": 0.6, "t2_prob": 0.4,
    }
    row.update(kw)
    return row


def _first_result(bundle, pair=("MI", "CSK")):
    hits = [r for r in bundle.results if r[1] == frozenset(pair)]
    assert hits, "fixture has no MI v CSK result"
    return min(hits, key=lambda r: r[0])


def test_history_requires_token(client):
    r = client.get("/history")
    assert r.status_code == 401 and r.json() == {"detail": "sign_in_required"}


def test_non_bearer_scheme_is_sign_in_required(client_with_supabase):
    c = client_with_supabase()
    r = c.get("/history", headers={"Authorization": "Basic abc"})
    assert r.status_code == 401 and r.json() == {"detail": "sign_in_required"}


def test_not_configured_is_503(client):
    r = client.get("/history", headers=AUTH)
    assert r.status_code == 503 and r.json() == {"detail": "history_not_configured"}


def test_expired_session_is_401_session_expired(client_with_supabase):
    c = client_with_supabase(user_status=401)
    r = c.get("/history", headers=AUTH)
    assert r.status_code == 401 and r.json()["detail"] == "session_expired"


def test_supabase_5xx_is_502(client_with_supabase):
    c = client_with_supabase(rows_status=500)
    r = c.get("/history", headers=AUTH)
    assert r.status_code == 502 and r.json() == {"detail": "history_unavailable"}


def test_supabase_network_error_is_502(client_with_supabase):
    def boom(request):
        raise httpx.ConnectError("down")

    c = client_with_supabase(handler=boom)
    r = c.get("/history", headers=AUTH)
    assert r.status_code == 502 and r.json() == {"detail": "history_unavailable"}


def test_non_json_rows_body_is_502(client_with_supabase):
    def handler(request):
        if request.url.path == "/rest/v1/predictions":
            return httpx.Response(200, text="<html>gateway</html>")
        return None

    c = client_with_supabase(handler=handler)
    r = c.get("/history", headers=AUTH)
    assert r.status_code == 502 and r.json() == {"detail": "history_unavailable"}


def test_non_json_user_body_is_502(client_with_supabase):
    def handler(request):
        if request.url.path == "/auth/v1/user":
            return httpx.Response(200, text="<html>gateway</html>")
        return None

    c = client_with_supabase(handler=handler)
    r = c.get("/history", headers=AUTH)
    assert r.status_code == 502 and r.json() == {"detail": "history_unavailable"}


def test_history_marks_outcome(client_with_supabase, bundle):
    d, _, winner = _first_result(bundle)
    created = (d - timedelta(days=1)).isoformat() + "T10:00:00+00:00"
    c = client_with_supabase(rows=[_row(created, predicted_winner=winner)])
    r = c.get("/history", headers=AUTH)
    assert r.status_code == 200
    assert r.json()[0]["outcome"] == {"winner": winner, "correct": True}


def test_history_normalises_old_streamlit_names(client_with_supabase, bundle):
    d, _, winner = _first_result(bundle)
    created = (d - timedelta(days=1)).isoformat() + "T10:00:00+00:00"
    c = client_with_supabase(rows=[_row(
        created, team1="Mumbai Indians", team2="Chennai Super Kings", predicted_winner="Mumbai Indians")])
    out = c.get("/history", headers=AUTH).json()[0]["outcome"]
    assert out["winner"] == winner and out["correct"] is (winner == "MI")


def test_history_outcome_none_outside_window(client_with_supabase, bundle):
    d, _, _ = _first_result(bundle)
    created = (d - timedelta(days=90)).isoformat() + "T10:00:00+00:00"
    c = client_with_supabase(rows=[_row(created)])
    first_after = [r for r in bundle.results if r[1] == frozenset({"MI", "CSK"})
                   and d - timedelta(days=90) <= r[0] <= d - timedelta(days=30)]
    out = c.get("/history", headers=AUTH).json()[0]["outcome"]
    assert (out is None) == (not first_after)


def test_insert_uses_user_id_from_auth(client_with_supabase):
    seen = {}

    def handler(request):
        if request.url.path == "/rest/v1/predictions" and request.method == "POST":
            seen["row"] = json.loads(request.content)
            seen["auth"] = request.headers["authorization"]
            seen["apikey"] = request.headers["apikey"]
            return httpx.Response(201, json=[_row("2026-04-01T00:00:00+00:00", id=7)])
        return None

    c = client_with_supabase(handler=handler)
    r = c.post("/history", json=BODY, headers=AUTH)
    assert r.status_code == 200 or r.status_code == 201
    assert seen["row"]["user_id"] == "user-123"
    assert seen["row"]["venue"] == "Wankhede Stadium"
    assert seen["row"]["toss_winner"] == "MI"
    assert seen["auth"] == "Bearer test-token" and seen["apikey"] == "test-anon-key"
    assert r.json()["id"] == 7


def test_delete(client_with_supabase):
    seen = {}

    def handler(request):
        if request.method == "DELETE":
            seen["q"] = str(request.url.params)
            return httpx.Response(204)
        return None

    c = client_with_supabase(handler=handler)
    r = c.delete("/history/5", headers=AUTH)
    assert r.status_code == 204
    assert "id=eq.5" in seen["q"]


def test_export_is_xlsx_with_header(client_with_supabase, bundle):
    d, _, winner = _first_result(bundle)
    created = (d - timedelta(days=1)).isoformat() + "T10:00:00+00:00"
    c = client_with_supabase(rows=[_row(created, predicted_winner=winner)])
    r = c.get("/history/export.xlsx", headers=AUTH)
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    assert "ipl-predictions.xlsx" in r.headers["content-disposition"]
    ws = openpyxl.load_workbook(io.BytesIO(r.content))["Predictions"]
    header = [c.value for c in ws[1]]
    assert header[:3] == ["created_at", "team1", "team2"]
    assert header[-2:] == ["actual_winner", "correct"]
    row = dict(zip(header, [c.value for c in ws[2]]))
    assert row["team1_xi"] == "a, b"
    assert row["actual_winner"] == winner and row["correct"] in (True, "TRUE", 1)
