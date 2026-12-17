from pydantic import BaseModel


class VenueOut(BaseModel):
    key: str
    label: str
    city: str
    home_team: str | None
    has_3d: bool
    data_url: str


class PlayerStatsOut(BaseModel):
    matches: int | None
    batting_sr: float | None
    avg_runs: float | None
    bowling_econ: float | None
    wickets: int | None


class PlayerOut(BaseModel):
    name: str
    role: str
    overseas: bool
    rating: int | None
    batting_rating: int | None
    bowling_rating: int | None
    stats_source: str
    stats: PlayerStatsOut


class TeamOut(BaseModel):
    name: str
    captain: str | None
    home_ground: str
    players: list[PlayerOut]
    default_xi: list[str]


class SquadsOut(BaseModel):
    season: int
    teams: dict[str, TeamOut]
