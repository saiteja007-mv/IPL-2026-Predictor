export const XI_NEEDS_ELEVEN = "A playing XI needs exactly 11 players.";

export const IMPACT_MUST_BE_BENCH =
  "The impact player must come from the bench.";

export const STALE_PREDICTION =
  "Can't reach the prediction server. Showing the last result.";

/** Shown instead of the "last result" line when there is no result for this matchup. */
export const PREDICTION_UNREACHABLE = "Can't reach the prediction server.";

export const PREDICTION_REFUSED =
  "The server didn't accept this setup. Reload the page to refresh the squads.";

export const PREDICTION_RATE_LIMITED =
  "Too many requests. Wait a moment and try again.";

export const TEAM_PLAYS_ITSELF = "A team can't play itself.";

export function tooManyOverseas(team: string): string {
  return `${team} already has 4 overseas players. Swap one of them out first.`;
}

export function overseasImpactRefused(team: string): string {
  return `${team} has 4 overseas players in the XI, so the impact player must be Indian.`;
}

export function notInSquad(player: string, team: string): string {
  return `${player} is not in the ${team} squad.`;
}

export function pickedTwice(player: string): string {
  return `${player} is picked twice.`;
}

export function noWicketkeeper(team: string): string {
  return `No wicketkeeper in ${team}'s XI.`;
}

export function noStatsFound(player: string): string {
  return `No stats found for ${player}; using average values.`;
}

export function unknownTeam(team: string): string {
  return `Unknown team ${team}.`;
}
