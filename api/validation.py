"""Squad and overseas rules, and the one 422 shape: {"detail": [{"field", "message"}]}."""
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from ipl_core.artifacts import Bundle

MAX_OVERSEAS = 4


class ApiValidationError(Exception):
    def __init__(self, errors: list[dict]):
        self.errors = errors


def err(field: str, message: str) -> dict:
    return {"field": field, "message": message}


def check_xi(b: Bundle, team: str, xi: list[str], field: str) -> list[dict]:
    errors = []
    squad = b.squads[team]
    in_squad, overseas = set(squad["squad"]), set(squad.get("overseas", []))
    if len(xi) != 11:
        errors.append(err(field, "A playing XI needs exactly 11 players."))
    seen: set[str] = set()
    for p in xi:
        if p not in in_squad:
            errors.append(err(field, f"{p} is not in the {team} squad."))
        elif p in seen:
            errors.append(err(field, f"{p} is picked twice."))
        seen.add(p)
    if len(seen & overseas) > MAX_OVERSEAS:
        errors.append(err(field, f"{team} already has 4 overseas players. Swap one of them out first."))
    return errors


def check_impact(b: Bundle, team: str, xi: list[str], impact: str | None, field: str) -> list[dict]:
    if not impact:
        return []
    squad = b.squads[team]
    if impact not in squad["squad"]:
        return [err(field, f"{impact} is not in the {team} squad.")]
    if impact in xi:
        return [err(field, "The impact player must come from the bench.")]
    if impact in squad.get("overseas", []) and len({p for p in xi if p in squad.get("overseas", [])}) >= MAX_OVERSEAS:
        return [err(field, f"{team} has 4 overseas players in the XI, so the impact player must be Indian.")]
    return []


def check_team(b: Bundle, team: str, field: str) -> list[dict]:
    return [] if team in b.squads else [err(field, f"Unknown team {team}.")]


def raise_if(errors: list[dict]) -> None:
    if errors:
        raise ApiValidationError(errors)


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ApiValidationError)
    async def _api(_: Request, exc: ApiValidationError):
        return JSONResponse({"detail": exc.errors}, status_code=422)

    @app.exception_handler(RequestValidationError)
    async def _pydantic(_: Request, exc: RequestValidationError):
        detail = [err(".".join(str(x) for x in e["loc"][1:]), e["msg"]) for e in exc.errors()]
        return JSONResponse({"detail": detail}, status_code=422)
