import io
from datetime import date, datetime, timedelta, timezone

import openpyxl
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel

from ipl_core.artifacts import Bundle
from ipl_core.features import normalize_team
from ipl_core.venues import VENUE_TABLE

from .deps import get_bundle
from .schemas import Code, PredictIn
from .validation import ApiValidationError, err
from .supabase import SessionExpired, SupabaseClient, SupabaseUnavailable

router = APIRouter()

OUTCOME_WINDOW_DAYS = 60
XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
COLUMNS = ["created_at", "team1", "team2", "venue", "toss_winner", "toss_decision", "team1_xi", "team2_xi",
           "team1_impact", "team2_impact", "predicted_winner", "t1_prob", "t2_prob", "actual_winner", "correct"]


class HistoryIn(PredictIn):
    t1_prob: float
    t2_prob: float
    predicted_winner: Code


def _token(request: Request) -> str:
    parts = (request.headers.get("authorization") or "").split()
    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise HTTPException(401, "sign_in_required")
    return parts[1]


def _auth(request: Request) -> tuple[SupabaseClient, str, dict]:
    token = _token(request)
    sb = getattr(request.app.state, "supabase", None)
    if sb is None:
        raise HTTPException(503, "history_not_configured")
    return sb, token, _call(sb.get_user, token)


def _call(fn, *args):
    try:
        return fn(*args)
    except SessionExpired:
        raise HTTPException(401, "session_expired") from None
    except SupabaseUnavailable:
        raise HTTPException(502, "history_unavailable") from None


def _created_date(value) -> date | None:
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc)
    return dt.date()


def _outcome(row: dict, bundle: Bundle) -> dict | None:
    start = _created_date(row.get("created_at"))
    if start is None:
        return None
    am = bundle.alias_map
    pair = frozenset({normalize_team(row.get("team1") or "", am), normalize_team(row.get("team2") or "", am)})
    end = start + timedelta(days=OUTCOME_WINDOW_DAYS)
    hits = [r for r in bundle.results if r[1] == pair and start <= r[0] <= end]
    if not hits:
        return None
    _, _, winner = min(hits, key=lambda r: r[0])
    predicted = normalize_team(row.get("predicted_winner") or "", am)
    return {"winner": winner, "correct": predicted == winner}


def _with_outcomes(rows: list[dict], bundle: Bundle) -> list[dict]:
    return [{**r, "outcome": _outcome(r, bundle)} for r in rows]


@router.get("/history")
def list_history(request: Request, bundle: Bundle = Depends(get_bundle)):
    sb, token, _ = _auth(request)
    return _with_outcomes(_call(sb.list_predictions, token), bundle)


@router.post("/history")
def save_history(body: HistoryIn, request: Request):
    sb, token, user = _auth(request)
    venue = VENUE_TABLE.get(body.venue_key)
    if venue is None:
        raise ApiValidationError([err("venue_key", f"Unknown venue {body.venue_key}.")])
    row = {
        "user_id": user["id"], "team1": body.team1, "team2": body.team2, "venue": venue.label,
        "toss_winner": body.toss_winner, "toss_decision": body.toss_decision,
        "team1_xi": body.team1_xi, "team2_xi": body.team2_xi,
        "team1_impact": body.team1_impact, "team2_impact": body.team2_impact,
        "predicted_winner": body.predicted_winner, "t1_prob": body.t1_prob, "t2_prob": body.t2_prob,
    }
    return _call(sb.insert_prediction, token, row)


@router.get("/history/export.xlsx")
def export_history(request: Request, bundle: Bundle = Depends(get_bundle)):
    sb, token, _ = _auth(request)
    rows = _with_outcomes(_call(sb.list_predictions, token), bundle)
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Predictions"
    ws.append(COLUMNS)
    for r in rows:
        out = r["outcome"]
        values = []
        for c in COLUMNS:
            if c == "actual_winner":
                v = out["winner"] if out else None
            elif c == "correct":
                v = out["correct"] if out else None
            else:
                v = r.get(c)
                if c in ("team1_xi", "team2_xi") and isinstance(v, list):
                    v = ", ".join(str(x) for x in v)
            values.append(v)
        ws.append(values)
    buf = io.BytesIO()
    wb.save(buf)
    return Response(buf.getvalue(), media_type=XLSX,
                    headers={"Content-Disposition": 'attachment; filename="ipl-predictions.xlsx"'})


@router.delete("/history/{id}", status_code=204)
def delete_history(id: int, request: Request):
    sb, token, _ = _auth(request)
    _call(sb.delete_prediction, token, id)
    return Response(status_code=204)
