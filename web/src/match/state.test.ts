import { describe, expect, it } from "vitest";
import type { components } from "@/lib/api-types";
import {
  IMPACT_MUST_BE_BENCH,
  STALE_PREDICTION,
  XI_NEEDS_ELEVEN,
  noStatsFound,
  noWicketkeeper,
  notInSquad,
  overseasImpactRefused,
  pickedTwice,
  tooManyOverseas,
} from "./copy";
import {
  fieldingTeam,
  initialState,
  reduce,
  toPredictBody,
  type MatchState,
} from "./state";

type PlayerOut = components["schemas"]["PlayerOut"];
type SquadsOut = components["schemas"]["SquadsOut"];
type VenueOut = components["schemas"]["VenueOut"];

function makePlayer(
  name: string,
  opts: { role?: string; overseas?: boolean } = {},
): PlayerOut {
  return {
    name,
    role: opts.role ?? "BAT",
    overseas: opts.overseas ?? false,
    rating: 75,
    batting_rating: 75,
    bowling_rating: 40,
    stats_source: "ipl",
    stats: {
      matches: 20,
      batting_sr: 135,
      avg_runs: 30,
      bowling_econ: 8.2,
      wickets: 5,
    },
  };
}

function makeFixtures(): { squads: SquadsOut; venues: VenueOut[] } {
  const miPlayers: PlayerOut[] = [
    // 7 Indian + 4 Overseas in default XI
    makePlayer("Rohit Sharma"),
    makePlayer("Suryakumar Yadav"),
    makePlayer("Tilak Varma"),
    makePlayer("Hardik Pandya", { role: "AR" }),
    makePlayer("Naman Dhir", { role: "AR" }),
    makePlayer("Jasprit Bumrah", { role: "BOWL" }),
    makePlayer("Deepak Chahar", { role: "BOWL" }),
    makePlayer("Ryan Rickelton", { role: "WK", overseas: true }),
    makePlayer("Will Jacks", { role: "AR", overseas: true }),
    makePlayer("Mitchell Santner", { role: "AR", overseas: true }),
    makePlayer("Trent Boult", { role: "BOWL", overseas: true }),
    // Bench: 2 Indian + 2 Overseas
    makePlayer("Robin Minz", { role: "WK" }),
    makePlayer("Karn Sharma", { role: "BOWL" }),
    makePlayer("Reece Topley", { role: "BOWL", overseas: true }),
    makePlayer("Corbin Bosch", { role: "AR", overseas: true }),
  ];

  const cskPlayers: PlayerOut[] = [
    // 8 Indian + 3 Overseas in default XI
    makePlayer("Ruturaj Gaikwad"),
    makePlayer("MS Dhoni", { role: "WK" }),
    makePlayer("Shivam Dube", { role: "AR" }),
    makePlayer("Ravindra Jadeja", { role: "AR" }),
    makePlayer("Ravichandran Ashwin", { role: "BOWL" }),
    makePlayer("Khaleel Ahmed", { role: "BOWL" }),
    makePlayer("Rahul Tripathi"),
    makePlayer("Anshul Kamboj", { role: "BOWL" }),
    makePlayer("Devon Conway", { overseas: true }),
    makePlayer("Noor Ahmad", { role: "BOWL", overseas: true }),
    makePlayer("Matheesha Pathirana", { role: "BOWL", overseas: true }),
    // Bench: 2 Indian + 2 Overseas
    makePlayer("Vijay Shankar", { role: "AR" }),
    makePlayer("Mukesh Choudhary", { role: "BOWL" }),
    makePlayer("Sam Curran", { role: "AR", overseas: true }),
    makePlayer("Rachin Ravindra", { role: "AR", overseas: true }),
  ];

  const rcbPlayers: PlayerOut[] = [
    makePlayer("Virat Kohli"),
    makePlayer("Rajat Patidar"),
    makePlayer("Jitesh Sharma", { role: "WK" }),
    makePlayer("Krunal Pandya", { role: "AR" }),
    makePlayer("Bhuvneshwar Kumar", { role: "BOWL" }),
    makePlayer("Yash Dayal", { role: "BOWL" }),
    makePlayer("Suyash Sharma", { role: "BOWL" }),
    makePlayer("Phil Salt", { role: "WK", overseas: true }),
    makePlayer("Liam Livingstone", { role: "AR", overseas: true }),
    makePlayer("Tim David", { role: "BAT", overseas: true }),
    makePlayer("Josh Hazlewood", { role: "BOWL", overseas: true }),
    // Bench
    makePlayer("Devdutt Padikkal"),
    makePlayer("Rasikh Salam", { role: "BOWL" }),
    makePlayer("Romario Shepherd", { role: "AR", overseas: true }),
  ];

  const squads: SquadsOut = {
    season: 2026,
    teams: {
      MI: {
        name: "Mumbai Indians",
        captain: "Hardik Pandya",
        home_ground: "Wankhede Stadium",
        players: miPlayers,
        default_xi: miPlayers.slice(0, 11).map((p) => p.name),
      },
      CSK: {
        name: "Chennai Super Kings",
        captain: "Ruturaj Gaikwad",
        home_ground: "MA Chidambaram Stadium",
        players: cskPlayers,
        default_xi: cskPlayers.slice(0, 11).map((p) => p.name),
      },
      RCB: {
        name: "Royal Challengers Bengaluru",
        captain: "Rajat Patidar",
        home_ground: "M Chinnaswamy Stadium",
        players: rcbPlayers,
        default_xi: rcbPlayers.slice(0, 11).map((p) => p.name),
      },
    },
  };

  const venues: VenueOut[] = [
    {
      key: "chepauk",
      label: "MA Chidambaram Stadium",
      city: "Chennai",
      home_team: "CSK",
      has_3d: true,
      data_url: "/stadiums/chepauk.json",
    },
    {
      key: "wankhede",
      label: "Wankhede Stadium",
      city: "Mumbai",
      home_team: "MI",
      has_3d: true,
      data_url: "/stadiums/wankhede.json",
    },
  ];

  return { squads, venues };
}

describe("copy strings", () => {
  it("matches the exact API error, warning, and stale copy", () => {
    expect(tooManyOverseas("MI")).toBe(
      "MI already has 4 overseas players. Swap one of them out first.",
    );
    expect(overseasImpactRefused("MI")).toBe(
      "MI has 4 overseas players in the XI, so the impact player must be Indian.",
    );
    expect(notInSquad("Virat Kohli", "MI")).toBe(
      "Virat Kohli is not in the MI squad.",
    );
    expect(pickedTwice("Rohit Sharma")).toBe("Rohit Sharma is picked twice.");
    expect(XI_NEEDS_ELEVEN).toBe("A playing XI needs exactly 11 players.");
    expect(IMPACT_MUST_BE_BENCH).toBe(
      "The impact player must come from the bench.",
    );
    expect(noWicketkeeper("MI")).toBe("No wicketkeeper in MI's XI.");
    expect(noStatsFound("Robin Minz")).toBe(
      "No stats found for Robin Minz; using average values.",
    );
    expect(STALE_PREDICTION).toBe(
      "Can't reach the prediction server. Showing the last result.",
    );
  });
});

describe("initialState, fieldingTeam, and toPredictBody", () => {
  it("starts with MI v CSK at wankhede, MI win toss and bat, default XIs", () => {
    const { squads, venues } = makeFixtures();
    const s = initialState(squads, venues);

    expect(s.team1).toBe("MI");
    expect(s.team2).toBe("CSK");
    expect(s.venueKey).toBe("wankhede");
    expect(s.toss).toEqual({ winner: "MI", decision: "bat" });
    expect(s.xi.MI).toEqual(squads.teams.MI.default_xi);
    expect(s.xi.MI).not.toBe(squads.teams.MI.default_xi);
    expect(s.xi.CSK).toEqual(squads.teams.CSK.default_xi);
    expect(s.impact).toEqual({ MI: null, CSK: null });
  });

  it("computes fieldingTeam from toss winner and decision", () => {
    const { squads, venues } = makeFixtures();
    const base = initialState(squads, venues);

    expect(fieldingTeam(base)).toBe("CSK");

    const miField: MatchState = {
      ...base,
      toss: { winner: "MI", decision: "field" },
    };
    expect(fieldingTeam(miField)).toBe("MI");

    const cskBat: MatchState = {
      ...base,
      toss: { winner: "CSK", decision: "bat" },
    };
    expect(fieldingTeam(cskBat)).toBe("MI");

    const cskField: MatchState = {
      ...base,
      toss: { winner: "CSK", decision: "field" },
    };
    expect(fieldingTeam(cskField)).toBe("CSK");
  });

  it("builds PredictIn via toPredictBody", () => {
    const { squads, venues } = makeFixtures();
    const s = initialState(squads, venues);
    const { state: withImpact } = reduce(
      s,
      { type: "setImpact", team: "MI", name: "Karn Sharma" },
      squads,
    );

    expect(toPredictBody(withImpact)).toEqual({
      team1: "MI",
      team2: "CSK",
      venue_key: "wankhede",
      toss_winner: "MI",
      toss_decision: "bat",
      team1_xi: withImpact.xi.MI,
      team2_xi: withImpact.xi.CSK,
      team1_impact: "Karn Sharma",
      team2_impact: null,
    });
  });
});

describe("reduce: swap rules", () => {
  it("swap refuses a fifth overseas player and preserves state identity", () => {
    const { squads, venues } = makeFixtures();
    const s = initialState(squads, venues);

    const { state: s2, error } = reduce(
      s,
      { type: "swap", team: "MI", out: "Rohit Sharma", in: "Reece Topley" },
      squads,
    );

    expect(error).toBe(
      "MI already has 4 overseas players. Swap one of them out first.",
    );
    expect(s2).toBe(s);
  });

  it("allows swapping one overseas player for another when XI has four", () => {
    const { squads, venues } = makeFixtures();
    const s = initialState(squads, venues);
    const prevMiXi = [...s.xi.MI];

    const { state: s2, error } = reduce(
      s,
      { type: "swap", team: "MI", out: "Trent Boult", in: "Reece Topley" },
      squads,
    );

    expect(error).toBeUndefined();
    expect(s2).not.toBe(s);
    expect(s2.xi.MI).toHaveLength(11);
    expect(s2.xi.MI).toContain("Reece Topley");
    expect(s2.xi.MI).not.toContain("Trent Boult");
    // Original state must not be mutated
    expect(s.xi.MI).toEqual(prevMiXi);
  });

  it("refuses swapping in a player not in the squad", () => {
    const { squads, venues } = makeFixtures();
    const s = initialState(squads, venues);

    const { state: s2, error } = reduce(
      s,
      { type: "swap", team: "MI", out: "Rohit Sharma", in: "Virat Kohli" },
      squads,
    );

    expect(error).toBe("Virat Kohli is not in the MI squad.");
    expect(s2).toBe(s);
  });

  it("refuses swapping in a player already in the XI", () => {
    const { squads, venues } = makeFixtures();
    const s = initialState(squads, venues);

    const { state: s2, error } = reduce(
      s,
      {
        type: "swap",
        team: "MI",
        out: "Rohit Sharma",
        in: "Suryakumar Yadav",
      },
      squads,
    );

    expect(error).toBe("Suryakumar Yadav is picked twice.");
    expect(s2).toBe(s);
  });

  it("refuses swapping out a player who is not in the XI", () => {
    const { squads, venues } = makeFixtures();
    const s = initialState(squads, venues);

    const { state: s2, error } = reduce(
      s,
      { type: "swap", team: "MI", out: "Karn Sharma", in: "Robin Minz" },
      squads,
    );

    expect(error).toBe("A playing XI needs exactly 11 players.");
    expect(s2).toBe(s);
  });

  it("clears the team's impact player when swapping that player into the XI", () => {
    const { squads, venues } = makeFixtures();
    const s0 = initialState(squads, venues);
    const { state: s1 } = reduce(
      s0,
      { type: "setImpact", team: "MI", name: "Karn Sharma" },
      squads,
    );
    expect(s1.impact.MI).toBe("Karn Sharma");

    const { state: s2, error } = reduce(
      s1,
      { type: "swap", team: "MI", out: "Deepak Chahar", in: "Karn Sharma" },
      squads,
    );

    expect(error).toBeUndefined();
    expect(s2).not.toBe(s1);
    expect(s2.xi.MI).toContain("Karn Sharma");
    expect(s2.impact.MI).toBeNull();
    // Old state untouched
    expect(s1.impact.MI).toBe("Karn Sharma");
  });
});

describe("reduce: setImpact rules", () => {
  it("overseas impact refused when XI has four", () => {
    const { squads, venues } = makeFixtures();
    const s = initialState(squads, venues);

    const { state: s2, error } = reduce(
      s,
      { type: "setImpact", team: "MI", name: "Reece Topley" },
      squads,
    );

    expect(error).toBe(
      "MI has 4 overseas players in the XI, so the impact player must be Indian.",
    );
    expect(s2).toBe(s);
  });

  it("allows an overseas impact when XI has fewer than four overseas", () => {
    const { squads, venues } = makeFixtures();
    const s = initialState(squads, venues);

    const { state: s2, error } = reduce(
      s,
      { type: "setImpact", team: "CSK", name: "Sam Curran" },
      squads,
    );

    expect(error).toBeUndefined();
    expect(s2).not.toBe(s);
    expect(s2.impact.CSK).toBe("Sam Curran");
    expect(s.impact.CSK).toBeNull();
  });

  it("refuses a player already in the XI as impact player", () => {
    const { squads, venues } = makeFixtures();
    const s = initialState(squads, venues);

    const { state: s2, error } = reduce(
      s,
      { type: "setImpact", team: "MI", name: "Rohit Sharma" },
      squads,
    );

    expect(error).toBe("The impact player must come from the bench.");
    expect(s2).toBe(s);
  });

  it("refuses a player not in the squad as impact player", () => {
    const { squads, venues } = makeFixtures();
    const s = initialState(squads, venues);

    const { state: s2, error } = reduce(
      s,
      { type: "setImpact", team: "MI", name: "Virat Kohli" },
      squads,
    );

    expect(error).toBe("Virat Kohli is not in the MI squad.");
    expect(s2).toBe(s);
  });

  it("clears the impact player when name is null", () => {
    const { squads, venues } = makeFixtures();
    const s0 = initialState(squads, venues);
    const { state: s1 } = reduce(
      s0,
      { type: "setImpact", team: "MI", name: "Karn Sharma" },
      squads,
    );
    const { state: s2, error } = reduce(
      s1,
      { type: "setImpact", team: "MI", name: null },
      squads,
    );

    expect(error).toBeUndefined();
    expect(s2).not.toBe(s1);
    expect(s2.impact.MI).toBeNull();
    expect(s1.impact.MI).toBe("Karn Sharma");
  });
});

describe("reduce: setTeams, setVenue, flipToss, setDecision", () => {
  it("setTeams resets both XIs and impacts, and falls back toss to team1 if old winner left", () => {
    const { squads, venues } = makeFixtures();
    const s0 = initialState(squads, venues);
    // Modify MI XI and impact first
    const { state: s1 } = reduce(
      s0,
      { type: "swap", team: "MI", out: "Deepak Chahar", in: "Karn Sharma" },
      squads,
    );
    const { state: s2 } = reduce(
      s1,
      { type: "setImpact", team: "CSK", name: "Sam Curran" },
      squads,
    );

    // Toss winner is MI; switching to CSK v RCB moves toss to CSK (team1)
    const { state: s3, error } = reduce(
      s2,
      { type: "setTeams", team1: "CSK", team2: "RCB" },
      squads,
    );

    expect(error).toBeUndefined();
    expect(s3).not.toBe(s2);
    expect(s3.team1).toBe("CSK");
    expect(s3.team2).toBe("RCB");
    expect(s3.xi.CSK).toEqual(squads.teams.CSK.default_xi);
    expect(s3.xi.RCB).toEqual(squads.teams.RCB.default_xi);
    expect(s3.impact).toEqual({ CSK: null, RCB: null });
    expect(s3.toss.winner).toBe("CSK");
  });

  it("setTeams preserves toss winner if still one of the two teams", () => {
    const { squads, venues } = makeFixtures();
    const s0 = initialState(squads, venues);
    // Toss winner is MI; switching to RCB v MI keeps MI as toss winner
    const { state: s1, error } = reduce(
      s0,
      { type: "setTeams", team1: "RCB", team2: "MI" },
      squads,
    );

    expect(error).toBeUndefined();
    expect(s1.toss.winner).toBe("MI");
  });

  it("setTeams refuses a team playing itself", () => {
    const { squads, venues } = makeFixtures();
    const s0 = initialState(squads, venues);
    const { state: s1, error } = reduce(
      s0,
      { type: "setTeams", team1: "MI", team2: "MI" },
      squads,
    );

    expect(error).toBeDefined();
    expect(s1).toBe(s0);
  });

  it("setVenue, flipToss, and setDecision return new states without mutation", () => {
    const { squads, venues } = makeFixtures();
    const s0 = initialState(squads, venues);

    const { state: s1 } = reduce(
      s0,
      { type: "setVenue", venueKey: "chepauk" },
      squads,
    );
    expect(s1).not.toBe(s0);
    expect(s1.venueKey).toBe("chepauk");
    expect(s0.venueKey).toBe("wankhede");

    const { state: s2 } = reduce(s1, { type: "flipToss" }, squads);
    expect(s2.toss.winner).toBe("CSK");
    expect(s1.toss.winner).toBe("MI");

    const { state: s3 } = reduce(
      s2,
      { type: "setDecision", decision: "field" },
      squads,
    );
    expect(s3.toss.decision).toBe("field");
    expect(s2.toss.decision).toBe("bat");
  });
});
