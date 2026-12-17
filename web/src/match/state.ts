import type { components } from "@/lib/api-types";
import {
  IMPACT_MUST_BE_BENCH,
  TEAM_PLAYS_ITSELF,
  XI_NEEDS_ELEVEN,
  notInSquad,
  overseasImpactRefused,
  pickedTwice,
  tooManyOverseas,
  unknownTeam,
} from "./copy";

export type SquadsOut = components["schemas"]["SquadsOut"];
export type TeamOut = components["schemas"]["TeamOut"];
export type PlayerOut = components["schemas"]["PlayerOut"];
export type VenueOut = components["schemas"]["VenueOut"];
export type PredictIn = components["schemas"]["PredictIn"];

export type TossDecision = PredictIn["toss_decision"];

export type MatchState = {
  team1: string;
  team2: string;
  venueKey: string;
  toss: {
    winner: string;
    decision: TossDecision;
  };
  xi: Record<string, string[]>;
  impact: Record<string, string | null>;
};

export type MatchAction =
  | { type: "setTeams"; team1: string; team2: string }
  | { type: "setVenue"; venueKey: string }
  | { type: "flipToss" }
  | { type: "setDecision"; decision: TossDecision }
  | { type: "swap"; team: string; out: string; in: string }
  | { type: "setImpact"; team: string; name: string | null };

export type ReduceResult = {
  state: MatchState;
  error?: string;
};

const MAX_OVERSEAS = 4;
const XI_SIZE = 11;

function indexPlayers(team: TeamOut): Map<string, PlayerOut> {
  return new Map(team.players.map((p) => [p.name, p]));
}

function countOverseas(
  xi: readonly string[],
  players: Map<string, PlayerOut>,
): number {
  let count = 0;
  for (const name of xi) {
    if (players.get(name)?.overseas) count += 1;
  }
  return count;
}

export function initialState(
  squads: SquadsOut,
  venues: VenueOut[],
): MatchState {
  const codes = Object.keys(squads.teams);
  const team1 = squads.teams.MI ? "MI" : (codes[0] ?? "MI");
  const team2 = squads.teams.CSK
    ? "CSK"
    : (codes.find((c) => c !== team1) ?? "CSK");
  const venueKey =
    venues.find((v) => v.key === "wankhede")?.key ??
    venues[0]?.key ??
    "wankhede";

  return {
    team1,
    team2,
    venueKey,
    toss: { winner: team1, decision: "bat" },
    xi: {
      [team1]: [...(squads.teams[team1]?.default_xi ?? [])],
      [team2]: [...(squads.teams[team2]?.default_xi ?? [])],
    },
    impact: {
      [team1]: null,
      [team2]: null,
    },
  };
}

export function fieldingTeam(state: MatchState): string {
  if (state.toss.decision === "field") return state.toss.winner;
  return state.toss.winner === state.team1 ? state.team2 : state.team1;
}

export function battingFirstTeam(state: MatchState): string {
  if (state.toss.decision === "bat") return state.toss.winner;
  return state.toss.winner === state.team1 ? state.team2 : state.team1;
}

export function toPredictBody(state: MatchState): PredictIn {
  return {
    team1: state.team1,
    team2: state.team2,
    venue_key: state.venueKey,
    toss_winner: state.toss.winner,
    toss_decision: state.toss.decision,
    team1_xi: [...(state.xi[state.team1] ?? [])],
    team2_xi: [...(state.xi[state.team2] ?? [])],
    team1_impact: state.impact[state.team1] ?? null,
    team2_impact: state.impact[state.team2] ?? null,
  };
}

export function reduce(
  state: MatchState,
  action: MatchAction,
  squads: SquadsOut,
): ReduceResult {
  switch (action.type) {
    case "setTeams": {
      const t1 = squads.teams[action.team1];
      if (!t1) return { state, error: unknownTeam(action.team1) };
      const t2 = squads.teams[action.team2];
      if (!t2) return { state, error: unknownTeam(action.team2) };
      if (action.team1 === action.team2) {
        return { state, error: TEAM_PLAYS_ITSELF };
      }

      const winner =
        state.toss.winner === action.team1 || state.toss.winner === action.team2
          ? state.toss.winner
          : action.team1;

      return {
        state: {
          ...state,
          team1: action.team1,
          team2: action.team2,
          toss: { ...state.toss, winner },
          xi: {
            [action.team1]: [...t1.default_xi],
            [action.team2]: [...t2.default_xi],
          },
          impact: {
            [action.team1]: null,
            [action.team2]: null,
          },
        },
      };
    }

    case "setVenue": {
      return {
        state: {
          ...state,
          venueKey: action.venueKey,
        },
      };
    }

    case "flipToss": {
      const winner =
        state.toss.winner === state.team1 ? state.team2 : state.team1;
      return {
        state: {
          ...state,
          toss: { ...state.toss, winner },
        },
      };
    }

    case "setDecision": {
      return {
        state: {
          ...state,
          toss: { ...state.toss, decision: action.decision },
        },
      };
    }

    case "swap": {
      const teamData = squads.teams[action.team];
      const currentXi = state.xi[action.team];
      if (!teamData || !currentXi) {
        return { state, error: unknownTeam(action.team) };
      }

      const players = indexPlayers(teamData);
      if (!players.has(action.in)) {
        return { state, error: notInSquad(action.in, action.team) };
      }
      if (currentXi.includes(action.in)) {
        return { state, error: pickedTwice(action.in) };
      }

      const outIdx = currentXi.indexOf(action.out);
      if (outIdx === -1 || currentXi.length !== XI_SIZE) {
        return { state, error: XI_NEEDS_ELEVEN };
      }

      const nextXi = currentXi.map((p, idx) => (idx === outIdx ? action.in : p));
      const overseasCount = countOverseas(nextXi, players);
      if (overseasCount > MAX_OVERSEAS) {
        return { state, error: tooManyOverseas(action.team) };
      }

      const currentImpact = state.impact[action.team] ?? null;
      const clearImpact =
        currentImpact === action.in ||
        (currentImpact !== null &&
          overseasCount >= MAX_OVERSEAS &&
          Boolean(players.get(currentImpact)?.overseas));

      return {
        state: {
          ...state,
          xi: { ...state.xi, [action.team]: nextXi },
          impact: clearImpact
            ? { ...state.impact, [action.team]: null }
            : state.impact,
        },
      };
    }

    case "setImpact": {
      const teamData = squads.teams[action.team];
      const currentXi = state.xi[action.team];
      if (!teamData || !currentXi) {
        return { state, error: unknownTeam(action.team) };
      }

      if (action.name === null) {
        return {
          state: {
            ...state,
            impact: { ...state.impact, [action.team]: null },
          },
        };
      }

      const players = indexPlayers(teamData);
      const player = players.get(action.name);
      if (!player) {
        return { state, error: notInSquad(action.name, action.team) };
      }
      if (currentXi.includes(action.name)) {
        return { state, error: IMPACT_MUST_BE_BENCH };
      }
      if (player.overseas && countOverseas(currentXi, players) >= MAX_OVERSEAS) {
        return { state, error: overseasImpactRefused(action.team) };
      }

      return {
        state: {
          ...state,
          impact: { ...state.impact, [action.team]: action.name },
        },
      };
    }
  }
}
