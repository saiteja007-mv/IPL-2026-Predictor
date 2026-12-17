from typing import Literal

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


class PredictIn(BaseModel):
    team1: str
    team2: str
    venue_key: str
    toss_winner: str
    toss_decision: Literal["bat", "field"]
    team1_xi: list[str]
    team2_xi: list[str]
    team1_impact: str | None = None
    team2_impact: str | None = None


class FactorOut(BaseModel):
    key: str
    label: str
    team1_value: float | None
    team2_value: float | None
    contribution: float


class ImpactInfo(BaseModel):
    player: str
    replaced: str | None
    used: bool
    delta_prob: float


class ImpactPair(BaseModel):
    team1: ImpactInfo | None
    team2: ImpactInfo | None


class XiPair(BaseModel):
    team1: list[str]
    team2: list[str]


class PredictOut(BaseModel):
    t1_prob: float
    t2_prob: float
    factors: list[FactorOut]
    impact: ImpactPair
    effective_xi: XiPair
    unknown: XiPair
    warnings: list[str]


class RecommendIn(BaseModel):
    team: str
    xi: list[str]
    bats_first: bool


class RecommendOut(BaseModel):
    player: str | None
