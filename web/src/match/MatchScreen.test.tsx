import { act, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { components } from "@/lib/api-types";
import {
  PREDICTION_UNREACHABLE,
  STALE_PREDICTION,
  XI_NEEDS_ELEVEN,
  tooManyOverseas,
} from "./copy";
import { formatStatsSource } from "./CardDetails";
import { LiveRegion } from "./LiveRegion";
import { MatchScreen } from "./MatchScreen";
import { ROLE_META } from "./PlayerCard";
import { WhyBars } from "./WhyBars";

type PlayerOut = components["schemas"]["PlayerOut"];
type SquadsOut = components["schemas"]["SquadsOut"];
type VenueOut = components["schemas"]["VenueOut"];
type PredictOut = components["schemas"]["PredictOut"];
type RecommendOut = components["schemas"]["RecommendOut"];

function makePlayer(
  name: string,
  opts: Partial<PlayerOut> = {},
): PlayerOut {
  return {
    name,
    role: opts.role ?? "BAT",
    overseas: opts.overseas ?? false,
    rating: opts.rating !== undefined ? opts.rating : 80,
    batting_rating: opts.batting_rating !== undefined ? opts.batting_rating : 80,
    bowling_rating: opts.bowling_rating !== undefined ? opts.bowling_rating : 40,
    stats_source: opts.stats_source ?? "ipl",
    stats: opts.stats ?? {
      matches: 42,
      batting_sr: 138.4,
      avg_runs: 31.2,
      bowling_econ: 8.1,
      wickets: 12,
    },
  };
}

function makeFixtures(): {
  squads: SquadsOut;
  venues: VenueOut[];
  predictOut: PredictOut;
} {
  const miPlayers: PlayerOut[] = [
    makePlayer("Rohit Sharma", { role: "BAT", rating: 86 }),
    makePlayer("Suryakumar Yadav", { role: "BAT", rating: 92 }),
    makePlayer("Tilak Varma", { role: "BAT", rating: 85 }),
    makePlayer("Hardik Pandya", { role: "AR", rating: 84 }),
    makePlayer("Naman Dhir", { role: "AR", rating: 74 }),
    makePlayer("Jasprit Bumrah", { role: "PACE", rating: 98 }),
    makePlayer("Deepak Chahar", { role: "PACE", rating: 79 }),
    makePlayer("Ryan Rickelton", { role: "WK", overseas: true, rating: 81 }),
    makePlayer("Will Jacks", { role: "AR", overseas: true, rating: 82 }),
    makePlayer("Mitchell Santner", { role: "SPIN", overseas: true, rating: 80 }),
    makePlayer("Trent Boult", { role: "PACE", overseas: true, rating: 88 }),
    // Bench
    makePlayer("Robin Minz", {
      role: "WK",
      rating: null,
      stats_source: "none",
      stats: {
        matches: null,
        batting_sr: null,
        avg_runs: null,
        bowling_econ: null,
        wickets: null,
      },
    }),
    makePlayer("Karn Sharma", { role: "SPIN", rating: 73, stats_source: "ipl" }),
    makePlayer("Reece Topley", {
      role: "PACE",
      overseas: true,
      rating: 76,
      stats_source: "t20_career",
    }),
    makePlayer("Corbin Bosch", {
      role: "AR",
      overseas: true,
      rating: 72,
      stats_source: "state_league",
    }),
  ];

  const cskPlayers: PlayerOut[] = [
    makePlayer("Ruturaj Gaikwad", { role: "BAT", rating: 89 }),
    makePlayer("MS Dhoni", { role: "WK", rating: 83 }),
    makePlayer("Shivam Dube", { role: "AR", rating: 82 }),
    makePlayer("Ravindra Jadeja", { role: "AR", rating: 87 }),
    makePlayer("Ravichandran Ashwin", { role: "SPIN", rating: 81 }),
    makePlayer("Khaleel Ahmed", { role: "PACE", rating: 78 }),
    makePlayer("Rahul Tripathi", { role: "BAT", rating: 77 }),
    makePlayer("Anshul Kamboj", { role: "PACE", rating: 70 }),
    makePlayer("Devon Conway", { role: "BAT", overseas: true, rating: 85 }),
    makePlayer("Noor Ahmad", { role: "SPIN", overseas: true, rating: 84 }),
    makePlayer("Matheesha Pathirana", { role: "PACE", overseas: true, rating: 86 }),
    // Bench
    makePlayer("Vijay Shankar", { role: "AR", rating: 71 }),
    makePlayer("Mukesh Choudhary", { role: "PACE", rating: 73 }),
    makePlayer("Sam Curran", { role: "AR", overseas: true, rating: 80 }),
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
    },
  };

  const venues: VenueOut[] = [
    {
      key: "wankhede",
      label: "Wankhede Stadium",
      city: "Mumbai",
      home_team: "MI",
      has_3d: false,
      data_url: "/venues/wankhede.json",
    },
    {
      key: "chepauk",
      label: "MA Chidambaram Stadium",
      city: "Chennai",
      home_team: "CSK",
      has_3d: false,
      data_url: "/venues/chepauk.json",
    },
  ];

  const predictOut: PredictOut = {
    t1_prob: 0.62,
    t2_prob: 0.38,
    factors: [
      {
        key: "rating",
        label: "Team rating",
        team1_value: 1580,
        team2_value: 1520,
        contribution: 0.35,
      },
      {
        key: "toss",
        label: "Toss",
        team1_value: null,
        team2_value: null,
        contribution: -0.15,
      },
      {
        key: "home",
        label: "Home ground",
        team1_value: 1,
        team2_value: 0,
        contribution: 0.52,
      },
    ],
    impact: { team1: null, team2: null },
    effective_xi: {
      team1: squads.teams.MI.default_xi,
      team2: squads.teams.CSK.default_xi,
    },
    unknown: { team1: [], team2: [] },
    warnings: [],
  };

  return { squads, venues, predictOut };
}

afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
});

describe("MatchScreen", () => {
  it("renders server-supplied data at once and does not refetch it", () => {
    vi.useFakeTimers();
    const { squads, venues, predictOut } = makeFixtures();
    const get = vi.fn(async () => {
      throw new Error("must not fetch");
    });
    const post = vi.fn(async () => predictOut);

    render(<MatchScreen initialData={{ squads, venues }} get={get} post={post} />);

    // No loading state, no GETs: the first render already has the match screen.
    expect(screen.queryByText("Loading squads…")).toBeNull();
    expect(screen.getByRole("group", { name: "Venue" })).toBeInTheDocument();
    expect(get).not.toHaveBeenCalled();
  });

  it("keyboard swap: Enter on XI card then bench card swaps them", async () => {
    vi.useFakeTimers();
    const { squads, venues, predictOut } = makeFixtures();
    const get = vi.fn(async (path: string) => {
      if (path === "/squads") return squads;
      if (path === "/venues") return venues;
      throw new Error(`Unexpected GET ${path}`);
    });
    const post = vi.fn(async (path: string) => {
      if (path === "/predict") return predictOut;
      if (path === "/recommend-impact") return { player: "Karn Sharma" } satisfies RecommendOut;
      throw new Error(`Unexpected POST ${path}`);
    });

    render(<MatchScreen get={get} post={post} />);

    // Flush initial GETs
    await act(async () => {
      await Promise.resolve();
    });

    const xiSection = screen.getByRole("region", { name: /Playing XI/i });
    const benchSection = screen.getByRole("region", { name: /Bench/i });

    const xiCard = within(xiSection).getByRole("button", {
      name: /Rohit Sharma/i,
    });
    const benchCard = within(benchSection).getByRole("button", {
      name: /Karn Sharma/i,
    });

    xiCard.focus();
    fireEvent.keyDown(xiCard, { key: "Enter" });
    expect(xiCard).toHaveAttribute("aria-pressed", "true");

    benchCard.focus();
    fireEvent.keyDown(benchCard, { key: "Enter" });

    // Karn Sharma is now in XI and Rohit Sharma is on the bench
    expect(
      within(xiSection).getByRole("button", { name: /Karn Sharma/i }),
    ).toBeInTheDocument();
    expect(
      within(benchSection).getByRole("button", { name: /Rohit Sharma/i }),
    ).toBeInTheDocument();
  });

  it("venue buttons expose aria-pressed for the selected venue", async () => {
    vi.useFakeTimers();
    const { squads, venues, predictOut } = makeFixtures();
    const get = vi.fn(async (path: string) =>
      path === "/squads" ? squads : venues,
    );
    const post = vi.fn(async (path: string) =>
      path === "/predict" ? predictOut : { player: null },
    );

    render(<MatchScreen get={get} post={post} />);
    await act(async () => {
      await Promise.resolve();
    });

    const wankhedeBtn = screen.getByRole("button", {
      name: /Wankhede Stadium/i,
    });
    const chepaukBtn = screen.getByRole("button", {
      name: /MA Chidambaram Stadium/i,
    });

    expect(wankhedeBtn).toHaveAttribute("aria-pressed", "true");
    expect(chepaukBtn).toHaveAttribute("aria-pressed", "false");

    fireEvent.click(chepaukBtn);

    expect(wankhedeBtn).toHaveAttribute("aria-pressed", "false");
    expect(chepaukBtn).toHaveAttribute("aria-pressed", "true");
  });

  it("live region announces the new chance after changes settle", async () => {
    vi.useFakeTimers();

    const { container, rerender } = render(
      <LiveRegion
        team1Name="Mumbai Indians"
        team2Name="Chennai Super Kings"
        t1Prob={0.55}
      />,
    );

    const live = container.querySelector("[aria-live='polite']");
    expect(live).not.toBeNull();
    expect(live?.textContent).toBe("");

    // Change before 600 ms settles
    await act(async () => {
      vi.advanceTimersByTime(300);
    });
    rerender(
      <LiveRegion
        team1Name="Mumbai Indians"
        team2Name="Chennai Super Kings"
        t1Prob={0.62}
      />,
    );

    // 599 ms after the last change: still quiet
    await act(async () => {
      vi.advanceTimersByTime(599);
    });
    expect(live?.textContent).toBe("");

    // At 600 ms: announces settled chance
    await act(async () => {
      vi.advanceTimersByTime(1);
    });
    expect(live?.textContent).toBe(
      "Mumbai Indians 62 percent, Chennai Super Kings 38 percent.",
    );
  });

  it("why bar points toward the team it helps", () => {
    const { predictOut } = makeFixtures();
    const { container } = render(
      <WhyBars
        factors={predictOut.factors}
        team1Code="MI"
        team2Code="CSK"
      />,
    );

    const rows = Array.from(container.querySelectorAll("[data-factor-key]"));
    // Ordered by |contribution| descending: home (0.52), rating (0.35), toss (0.15)
    expect(rows.map((r) => r.getAttribute("data-factor-key"))).toEqual([
      "home",
      "rating",
      "toss",
    ]);

    // contribution > 0 -> bar on team1 side, labelled with MI
    const homeRow = rows[0] as HTMLElement;
    expect(homeRow.querySelector("[data-bar-side='team1']")).not.toBeNull();
    // every bar carries the outline that keeps dark team colours visible (WCAG 1.4.11)
    expect(
      homeRow.querySelector("[data-bar-side='team1']")?.getAttribute("style"),
    ).toMatch(/border: 2px solid/i);
    expect(homeRow.querySelector("[data-bar-side='team2']")).toBeNull();
    expect(within(homeRow).getByText("MI")).toBeInTheDocument();

    // contribution < 0 -> bar on team2 side, labelled with CSK
    const tossRow = rows[2] as HTMLElement;
    expect(tossRow.querySelector("[data-bar-side='team2']")).not.toBeNull();
    expect(tossRow.querySelector("[data-bar-side='team1']")).toBeNull();
    expect(within(tossRow).getByText("CSK")).toBeInTheDocument();
  });

  it("stale banner shows and controls stay enabled when the API fails", async () => {
    vi.useFakeTimers();
    const { squads, venues, predictOut } = makeFixtures();
    const get = vi.fn(async (path: string) =>
      path === "/squads" ? squads : venues,
    );
    let failPredict = false;
    const post = vi.fn(async (path: string) => {
      if (path === "/predict") {
        if (failPredict) throw new Error("Network down");
        return predictOut;
      }
      return { player: null };
    });

    render(<MatchScreen get={get} post={post} />);
    await act(async () => {
      await Promise.resolve();
    });

    // First prediction succeeds after 250 ms debounce
    await act(async () => {
      vi.advanceTimersByTime(250);
      await Promise.resolve();
    });
    expect(screen.queryByText(STALE_PREDICTION)).not.toBeInTheDocument();

    // Trigger a state change while API is down
    failPredict = true;
    const coin = screen.getByRole("button", {
      name: /Toss won by MI\. Change toss winner/i,
    });
    fireEvent.click(coin);

    await act(async () => {
      vi.advanceTimersByTime(250);
      await Promise.resolve();
    });

    expect(screen.getByText(STALE_PREDICTION)).toBeInTheDocument();
    // Controls stay enabled
    expect(
      screen.getByRole("button", {
        name: /Toss won by CSK\. Change toss winner/i,
      }),
    ).toBeEnabled();
    expect(screen.getByRole("button", { name: "Bat" })).toBeEnabled();
    expect(screen.getByRole("button", { name: "Bowl" })).toBeEnabled();
    expect(
      screen.getByRole("button", { name: /MA Chidambaram Stadium/i }),
    ).toBeEnabled();
  });

  it("a team change clears the deck selection instead of failing the next swap with a wrong error", async () => {
    vi.useFakeTimers();
    const { squads, venues, predictOut } = makeFixtures();
    const get = vi.fn(async (path: string) => (path === "/squads" ? squads : venues));
    const post = vi.fn(async (path: string) =>
      path === "/predict" ? predictOut : { player: null },
    );

    render(<MatchScreen get={get} post={post} />);
    await act(async () => {
      await Promise.resolve();
    });

    const xi = () => screen.getByRole("region", { name: /Playing XI/i });
    const bench = () => screen.getByRole("region", { name: /Bench/i });
    const press = (el: HTMLElement) => {
      el.focus();
      fireEvent.keyDown(el, { key: "Enter" });
    };

    // Make a non-default XI (Karn in, Rohit out) and select Karn.
    press(within(xi()).getByRole("button", { name: /Rohit Sharma/i }));
    press(within(bench()).getByRole("button", { name: /Karn Sharma/i }));
    const karn = within(xi()).getByRole("button", { name: /Karn Sharma/i });
    press(karn);
    expect(karn).toHaveAttribute("aria-pressed", "true");

    // Swapping the teams resets both XIs to their defaults: Karn is back on the bench.
    fireEvent.click(screen.getByRole("button", { name: "Swap teams" }));
    expect(
      within(bench()).getByRole("button", { name: /Karn Sharma/i }),
    ).toBeInTheDocument();

    // The old selection is gone, so a bench tap asks for a pick first (no "exactly 11" error).
    press(within(bench()).getByRole("button", { name: /Reece Topley/i }));
    expect(screen.queryByText(XI_NEEDS_ELEVEN)).not.toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(screen.getByText(/Pick a card in the XI/i)).toBeInTheDocument();
  });

  it("after a team change the old matchup's number is neither shown nor announced", async () => {
    vi.useFakeTimers();
    const { squads, venues, predictOut } = makeFixtures();
    const get = vi.fn(async (path: string) => (path === "/squads" ? squads : venues));
    let failPredict = false;
    const post = vi.fn(async (path: string) => {
      if (path === "/predict") {
        if (failPredict) throw new Error("Network down");
        return predictOut;
      }
      return { player: null };
    });

    render(<MatchScreen get={get} post={post} />);
    await act(async () => {
      await Promise.resolve();
    });
    await act(async () => {
      vi.advanceTimersByTime(250);
      await Promise.resolve();
    });
    await act(async () => {
      vi.advanceTimersByTime(700);
    });
    expect(screen.getByTestId("score-team1")).toHaveTextContent("62%");
    expect(screen.getByTestId("live-region")).toHaveTextContent(
      "Mumbai Indians 62 percent",
    );

    failPredict = true;
    fireEvent.click(screen.getByRole("button", { name: "Swap teams" }));

    // Straight away: pending, not the old number under the new names.
    expect(screen.getByTestId("score-team1")).toHaveTextContent("–");
    expect(screen.getByTestId("score-team2")).toHaveTextContent("–");

    await act(async () => {
      vi.advanceTimersByTime(250);
      await Promise.resolve();
    });
    await act(async () => {
      vi.advanceTimersByTime(700);
    });
    expect(screen.getByTestId("score-team1")).toHaveTextContent("–");
    expect(screen.getByTestId("live-region")).toBeEmptyDOMElement();
    // No result for this matchup, so the banner must not claim to show "the last result".
    expect(screen.getByText(PREDICTION_UNREACHABLE)).toBeInTheDocument();
    expect(screen.queryByText(STALE_PREDICTION)).not.toBeInTheDocument();
  });

  it("the recommended bench card is labelled Recommended", async () => {
    vi.useFakeTimers();
    const { squads, venues, predictOut } = makeFixtures();
    const get = vi.fn(async (path: string) =>
      path === "/squads" ? squads : venues,
    );
    const post = vi.fn(async (path: string) => {
      if (path === "/predict") return predictOut;
      if (path === "/recommend-impact") {
        return { player: "Karn Sharma" } satisfies RecommendOut;
      }
      throw new Error(`Unexpected POST ${path}`);
    });

    render(<MatchScreen get={get} post={post} />);
    await act(async () => {
      await Promise.resolve();
    });
    await act(async () => {
      vi.advanceTimersByTime(250);
      await Promise.resolve();
    });

    const benchSection = screen.getByRole("region", { name: /Bench/i });
    const karnBtn = within(benchSection).getByRole("button", {
      name: /Karn Sharma/i,
    });
    expect(within(karnBtn).getByText("Recommended")).toBeInTheDocument();
  });

  it("refuses a fifth overseas player in role=alert and opens CardDetails with stats source", async () => {
    vi.useFakeTimers();
    const { squads, venues, predictOut } = makeFixtures();
    const get = vi.fn(async (path: string) =>
      path === "/squads" ? squads : venues,
    );
    const post = vi.fn(async (path: string) =>
      path === "/predict"
        ? { ...predictOut, warnings: ["No wicketkeeper in MI's XI."] }
        : { player: null },
    );

    render(<MatchScreen get={get} post={post} />);
    await act(async () => {
      await Promise.resolve();
    });
    await act(async () => {
      vi.advanceTimersByTime(250);
      await Promise.resolve();
    });

    // Prediction warning visible under score bar
    expect(screen.getByText("No wicketkeeper in MI's XI.")).toBeInTheDocument();

    // Attempt invalid 5th overseas swap: Indian Rohit out, overseas Reece Topley in
    const xiSection = screen.getByRole("region", { name: /Playing XI/i });
    const benchSection = screen.getByRole("region", { name: /Bench/i });
    fireEvent.click(
      within(xiSection).getByRole("button", { name: /Rohit Sharma/i }),
    );
    fireEvent.click(
      within(benchSection).getByRole("button", { name: /Reece Topley/i }),
    );

    expect(screen.getByRole("alert")).toHaveTextContent(tooManyOverseas("MI"));

    // Open CardDetails for Reece Topley (stats_source: "t20_career" -> "T20 career")
    const topleyTile = within(benchSection)
      .getByRole("button", { name: /Reece Topley/i })
      .closest("[data-player-tile]") as HTMLElement;
    fireEvent.click(
      within(topleyTile).getByRole("button", { name: /View stats/i }),
    );
    const dialog = screen.getByRole("dialog");
    expect(within(dialog).getByText("Reece Topley")).toBeInTheDocument();
    expect(within(dialog).getByText(/T20 career/i)).toBeInTheDocument();
  });

  it("renders custom groundSlot when provided and shows Try again on initial load error", async () => {
    const failingGet = vi.fn(async () => {
      throw new Error("Offline");
    });
    const { unmount } = render(<MatchScreen get={failingGet} />);
    await act(async () => {
      await Promise.resolve();
    });
    expect(screen.getByRole("button", { name: /Try again/i })).toBeInTheDocument();
    unmount();

    const { squads, venues, predictOut } = makeFixtures();
    const okGet = vi.fn(async (path: string) =>
      path === "/squads" ? squads : venues,
    );
    const okPost = vi.fn(async (path: string) =>
      path === "/predict" ? predictOut : { player: null },
    );

    render(
      <MatchScreen
        get={okGet}
        post={okPost}
        groundSlot={() => <div data-testid="custom-3d-ground">3D Stadium</div>}
      />,
    );
    await act(async () => {
      await Promise.resolve();
    });
    expect(screen.getByTestId("custom-3d-ground")).toBeInTheDocument();
  });

  it("groundSlot receives the match context, and a null result keeps the 2D field", async () => {
    const { squads, venues, predictOut } = makeFixtures();
    const get = vi.fn(async (path: string) =>
      path === "/squads" ? squads : venues,
    );
    const post = vi.fn(async (path: string) =>
      path === "/predict" ? predictOut : { player: null },
    );
    const slot = vi.fn(() => null);
    render(<MatchScreen get={get} post={post} groundSlot={slot} />);
    await act(async () => {
      await Promise.resolve();
    });
    expect(slot).toHaveBeenCalled();
    const ctx = slot.mock.calls[slot.mock.calls.length - 1] as unknown as [
      { venueKey: string; fieldingXI: string[]; ballT: number },
    ];
    expect(ctx[0].venueKey).toBe(venues[0].key);
    expect(ctx[0].fieldingXI).toHaveLength(11);
    expect(typeof ctx[0].ballT).toBe("number");
    expect(screen.getAllByRole("img").length).toBeGreaterThan(0);
  });

  it("DecisionToggle maps Bowl to field and PlayerCard shows dash for missing rating and skips shake under reduced motion", async () => {
    vi.useFakeTimers();
    const { squads, venues, predictOut } = makeFixtures();
    const get = vi.fn(async (path: string) =>
      path === "/squads" ? squads : venues,
    );
    const post = vi.fn(async (path: string) =>
      path === "/predict" ? predictOut : { player: null },
    );

    const originalMatchMedia = window.matchMedia;
    Object.defineProperty(window, "matchMedia", {
      configurable: true,
      writable: true,
      value: vi.fn((query: string) => ({
        matches: query === "(prefers-reduced-motion: reduce)",
        media: query,
        onchange: null,
        addListener: vi.fn(),
        removeListener: vi.fn(),
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
        dispatchEvent: vi.fn(),
      })),
    });

    try {
      render(<MatchScreen get={get} post={post} />);
      await act(async () => {
        await Promise.resolve();
      });

      const batBtn = screen.getByRole("button", { name: "Bat" });
      const bowlBtn = screen.getByRole("button", { name: "Bowl" });
      expect(batBtn).toHaveAttribute("aria-pressed", "true");
      expect(bowlBtn).toHaveAttribute("aria-pressed", "false");

      fireEvent.click(bowlBtn);
      expect(bowlBtn).toHaveAttribute("aria-pressed", "true");

      await act(async () => {
        vi.advanceTimersByTime(250);
        await Promise.resolve();
      });
      expect(post).toHaveBeenCalledWith(
        "/predict",
        expect.objectContaining({ toss_decision: "field" }),
        expect.anything(),
      );

      // Robin Minz has rating: null -> displays en-dash "–"
      const benchSection = screen.getByRole("region", { name: /Bench/i });
      const minzBtn = within(benchSection).getByRole("button", {
        name: /Robin Minz/i,
      });
      expect(within(minzBtn).getByText("–")).toBeInTheDocument();

      // Clicking bench card without XI selected skips card-shake under reduced motion
      fireEvent.click(minzBtn);
      expect(minzBtn.className).not.toContain("card-shake");

      // Verify all 4 stats source labels and 5 R27 role edge colours
      expect(formatStatsSource("ipl")).toBe("IPL");
      expect(formatStatsSource("t20_career")).toBe("T20 career");
      expect(formatStatsSource("state_league")).toBe("State league");
      expect(formatStatsSource("none")).toBe("No stats found");
      expect(ROLE_META.BAT.color).toBe("#F2B705");
      expect(ROLE_META.WK.color).toBe("#9B7BE0");
      expect(ROLE_META.AR.color).toBe("#3DBE8B");
      expect(ROLE_META.PACE.color).toBe("#4AA3DF");
      expect(ROLE_META.SPIN.color).toBe("#E07B9B");
    } finally {
      Object.defineProperty(window, "matchMedia", {
        configurable: true,
        writable: true,
        value: originalMatchMedia,
      });
    }
  });

  it("activating the toss coin with the keyboard keeps focus on the coin button when motion is allowed", async () => {
    vi.useFakeTimers();
    const { squads, venues, predictOut } = makeFixtures();
    const get = vi.fn(async (path: string) =>
      path === "/squads" ? squads : venues,
    );
    const post = vi.fn(async (path: string) =>
      path === "/predict" ? predictOut : { player: null },
    );

    const originalMatchMedia = window.matchMedia;
    Object.defineProperty(window, "matchMedia", {
      configurable: true,
      writable: true,
      value: vi.fn((query: string) => ({
        matches: false,
        media: query,
        onchange: null,
        addListener: vi.fn(),
        removeListener: vi.fn(),
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
        dispatchEvent: vi.fn(),
      })),
    });

    try {
      render(<MatchScreen get={get} post={post} />);
      await act(async () => {
        await Promise.resolve();
      });

      const coin = screen.getByRole("button", {
        name: /Toss won by MI\. Change toss winner/i,
      });
      coin.focus();
      expect(document.activeElement).toBe(coin);

      fireEvent.keyDown(coin, { key: "Enter" });
      expect(coin).toHaveAttribute(
        "aria-label",
        "Toss won by CSK. Change toss winner",
      );
      expect(coin.className).toContain("coin-flip");
      expect(document.activeElement).toBe(coin);

      // Re-activating before animationEnd replays without losing focus
      const firstAnimClass = coin.className.match(/coin-flip(?:-[ab])?/)?.[0];
      fireEvent.click(coin);
      expect(coin).toHaveAttribute(
        "aria-label",
        "Toss won by MI. Change toss winner",
      );
      expect(document.activeElement).toBe(coin);
      const secondAnimClass = coin.className.match(/coin-flip(?:-[ab])?/)?.[0];
      expect(secondAnimClass).toBeTruthy();
      expect(secondAnimClass).not.toBe(firstAnimClass);

      // Animation end clears the class while keeping focus
      fireEvent.animationEnd(coin);
      fireEvent(coin, new Event("webkitAnimationEnd", { bubbles: true }));
      expect(coin.className).not.toContain("coin-flip");
      expect(document.activeElement).toBe(coin);
    } finally {
      Object.defineProperty(window, "matchMedia", {
        configurable: true,
        writable: true,
        value: originalMatchMedia,
      });
    }
  });

  it("keeps focus on the bench card button after a refused 5th overseas swap and clears shake afterwards", async () => {
    vi.useFakeTimers();
    const { squads, venues, predictOut } = makeFixtures();
    const get = vi.fn(async (path: string) =>
      path === "/squads" ? squads : venues,
    );
    const post = vi.fn(async (path: string) =>
      path === "/predict" ? predictOut : { player: null },
    );

    const originalMatchMedia = window.matchMedia;
    Object.defineProperty(window, "matchMedia", {
      configurable: true,
      writable: true,
      value: vi.fn((query: string) => ({
        matches: false,
        media: query,
        onchange: null,
        addListener: vi.fn(),
        removeListener: vi.fn(),
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
        dispatchEvent: vi.fn(),
      })),
    });

    try {
      render(<MatchScreen get={get} post={post} />);
      await act(async () => {
        await Promise.resolve();
      });

      const xiSection = screen.getByRole("region", { name: /Playing XI/i });
      const benchSection = screen.getByRole("region", { name: /Bench/i });

      const xiCard = within(xiSection).getByRole("button", {
        name: /Rohit Sharma/i,
      });
      const topleyBtn = within(benchSection).getByRole("button", {
        name: /Reece Topley/i,
      });

      xiCard.focus();
      fireEvent.keyDown(xiCard, { key: "Enter" });

      topleyBtn.focus();
      expect(document.activeElement).toBe(topleyBtn);
      fireEvent.keyDown(topleyBtn, { key: "Enter" });

      expect(screen.getByRole("alert")).toHaveTextContent(
        tooManyOverseas("MI"),
      );
      expect(topleyBtn.className).toContain("card-shake");
      expect(document.activeElement).toBe(topleyBtn);

      // Animation end clears shakeTarget
      fireEvent.animationEnd(topleyBtn);
      fireEvent(topleyBtn, new Event("webkitAnimationEnd", { bubbles: true }));
      expect(topleyBtn.className).not.toContain("card-shake");
      expect(document.activeElement).toBe(topleyBtn);

      // Refusal again, then a successful swap clears shakeTarget even without animationEnd
      fireEvent.keyDown(topleyBtn, { key: "Enter" });
      expect(topleyBtn.className).toContain("card-shake");
      expect(document.activeElement).toBe(topleyBtn);

      const karnBtn = within(benchSection).getByRole("button", {
        name: /Karn Sharma/i,
      });
      fireEvent.click(karnBtn);
      expect(topleyBtn.className).not.toContain("card-shake");
    } finally {
      Object.defineProperty(window, "matchMedia", {
        configurable: true,
        writable: true,
        value: originalMatchMedia,
      });
    }
  });

  it("no tile, slot, or toggle wrapper around a focusable button has overflow-hidden", async () => {
    vi.useFakeTimers();
    const { squads, venues, predictOut } = makeFixtures();
    const get = vi.fn(async (path: string) =>
      path === "/squads" ? squads : venues,
    );
    const post = vi.fn(async (path: string) =>
      path === "/predict" ? predictOut : { player: null },
    );

    render(<MatchScreen get={get} post={post} />);
    await act(async () => {
      await Promise.resolve();
    });

    // Pick an impact player so the Clear impact button is rendered inside the slot too
    const impactBtn = screen.getByRole("button", {
      name: /Impact player slot/i,
    });
    fireEvent.click(impactBtn);
    const benchSection = screen.getByRole("region", { name: /Bench/i });
    fireEvent.click(
      within(benchSection).getByRole("button", { name: /Karn Sharma/i }),
    );
    expect(
      screen.getByRole("button", { name: /Clear impact player/i }),
    ).toBeInTheDocument();

    const allButtons = screen.getAllByRole("button");
    expect(allButtons.length).toBeGreaterThan(0);

    for (const button of allButtons) {
      const parent = button.parentElement;
      expect(parent).not.toBeNull();
      expect(parent?.className ?? "").not.toMatch(/\boverflow-hidden\b/);
    }

    // Active white Bat button uses the dark dual ring (.card-focus)
    const batBtn = screen.getByRole("button", { name: "Bat" });
    expect(batBtn.className).toContain("card-focus");
  });

  it("keeps player names, roles, and Recommended badge readable across 2-col and lg:3-col deck grids", async () => {
    vi.useFakeTimers();
    const { squads, venues, predictOut } = makeFixtures();
    const get = vi.fn(async (path: string) =>
      path === "/squads" ? squads : venues,
    );
    const post = vi.fn(async (path: string) => {
      if (path === "/predict") return predictOut;
      if (path === "/recommend-impact") {
        return { player: "Karn Sharma" } satisfies RecommendOut;
      }
      throw new Error(`Unexpected POST ${path}`);
    });

    render(<MatchScreen get={get} post={post} />);
    await act(async () => {
      await Promise.resolve();
    });
    await act(async () => {
      vi.advanceTimersByTime(250);
      await Promise.resolve();
    });

    const xiSection = screen.getByRole("region", { name: /Playing XI/i });
    const benchSection = screen.getByRole("region", { name: /Bench/i });

    // Check an XI PlayerCard with a long name ("Suryakumar Yadav")
    const suryaBtn = within(xiSection).getByRole("button", {
      name: /Suryakumar Yadav/i,
    });
    expect(suryaBtn.className).toMatch(/\bmin-w-0\b/);
    expect(suryaBtn.className).toMatch(/\bflex-1\b/);
    expect(suryaBtn.className).not.toMatch(/\bw-full\b/);
    expect(suryaBtn.className).toMatch(/\bcard-focus\b/);

    const firstNameEl = within(suryaBtn).getByText("Suryakumar");
    const lastNameEl = within(suryaBtn).getByText("Yadav");
    const roleEl = within(suryaBtn).getByText("Bat");
    const ratingEl = within(suryaBtn).getByText("92");

    expect(firstNameEl.className).toMatch(/\btruncate\b/);
    expect(lastNameEl.className).toMatch(/\bline-clamp-2\b/);
    expect(lastNameEl.className).toMatch(/\bbreak-words\b/);
    expect(lastNameEl.className).not.toMatch(/\btruncate\b/);
    expect(roleEl.className).toMatch(/\bmin-w-0\b/);
    expect(roleEl.className).not.toMatch(/\btruncate\b/);
    expect(ratingEl.className).toMatch(/\bshrink-0\b/);

    // All five role labels render in full without truncate
    for (const roleText of ["Bat", "Keeper", "All-round", "Pace", "Spin"]) {
      const roleNodes = within(xiSection).getAllByText(roleText);
      expect(roleNodes.length).toBeGreaterThan(0);
      for (const node of roleNodes) {
        expect(node.className).not.toMatch(/\btruncate\b/);
      }
    }

    // Check XI grid parent and tile wrapper + 44px sibling View stats button
    const suryaTile = suryaBtn.closest("[data-player-tile]") as HTMLElement;
    expect(suryaTile.className).toMatch(/\bmin-w-0\b/);
    expect(suryaTile.className).not.toMatch(/\boverflow-(?:hidden|clip)\b/);
    const xiGrid = suryaTile.parentElement as HTMLElement;
    expect(xiGrid).toHaveClass("grid", "grid-cols-2", "lg:grid-cols-3");
    expect(xiGrid.className).not.toMatch(/\b(?:sm|md):grid-cols-3\b/);

    const statsBtn = within(suryaTile).getByRole("button", {
      name: /View stats/i,
    });
    expect(statsBtn).toHaveClass("min-h-[44px]", "min-w-[44px]", "shrink-0");
    expect(statsBtn).toHaveClass("card-focus");

    // Check bench grid parent, bench PlayerCard, and Recommended badge
    const benchCard = within(benchSection).getByRole("button", {
      name: /Karn Sharma/i,
    });
    expect(benchCard).toHaveClass("min-w-0", "flex-1");
    expect(benchCard).not.toHaveClass("w-full");
    const benchLastNameEl = within(benchCard).getByText("Sharma");
    expect(benchLastNameEl).toHaveClass("line-clamp-2", "break-words");
    expect(benchLastNameEl).not.toHaveClass("truncate");

    const recommendedBadge = within(benchCard).getByText("Recommended");
    expect(recommendedBadge.textContent).toBe("Recommended");
    expect(recommendedBadge.className).not.toMatch(/\btruncate\b/);
    expect(recommendedBadge.parentElement).toHaveClass("flex-col");

    const benchTile = benchCard.closest("[data-player-tile]") as HTMLElement;
    expect(benchTile).toHaveClass("min-w-0");
    expect(benchTile.className).not.toMatch(/\boverflow-(?:hidden|clip)\b/);
    const benchGrid = benchTile.parentElement as HTMLElement;
    expect(benchGrid).toHaveClass("grid", "grid-cols-2", "lg:grid-cols-3");
    expect(benchGrid.className).not.toMatch(/\b(?:sm|md):grid-cols-3\b/);

    // Check Impact slot button (empty and filled) and Clear impact button
    const impactBtn = screen.getByRole("button", {
      name: /Impact player slot/i,
    });
    expect(impactBtn).toHaveClass("min-w-0", "flex-1");
    expect(within(impactBtn).getByText("Pick one")).toHaveClass(
      "line-clamp-2",
      "break-words",
    );
    expect(within(impactBtn).getByText("Pick one")).not.toHaveClass("truncate");
    expect(impactBtn.parentElement).toHaveClass("min-w-0");
    expect(impactBtn.parentElement?.className ?? "").not.toMatch(
      /\boverflow-(?:hidden|clip)\b/,
    );

    fireEvent.click(impactBtn);
    fireEvent.click(benchCard);
    const filledImpactBtn = screen.getByRole("button", {
      name: /Impact player slot, Karn Sharma/i,
    });
    expect(within(filledImpactBtn).getByText("Sharma")).toHaveClass(
      "line-clamp-2",
      "break-words",
    );
    expect(within(filledImpactBtn).getByText("Sharma")).not.toHaveClass(
      "truncate",
    );
    const clearBtn = screen.getByRole("button", {
      name: /Clear impact player/i,
    });
    expect(clearBtn).toHaveClass("min-h-[44px]", "min-w-[44px]", "shrink-0");
  });
});
