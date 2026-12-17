"use client";

import { useCallback, useEffect, useId, useState, type ReactNode } from "react";
import { Field2D } from "@/ground/Field2D";
import type { GroundSlotContext } from "@/ground/types";
import { loadVenue, type VenueData } from "@/ground/venueData";
import { apiGet, apiPost } from "@/lib/api";
import { PREDICTION_UNREACHABLE, STALE_PREDICTION } from "./copy";
import { DecisionToggle } from "./DecisionToggle";
import { Deck } from "./Deck";
import { LiveRegion } from "./LiveRegion";
import { SaveButton } from "./SaveButton";
import { ScoreBar } from "./ScoreBar";
import { StaleBanner } from "./StaleBanner";
import {
  fieldingTeam,
  initialState,
  reduce,
  toPredictBody,
  type MatchAction,
  type MatchState,
  type SquadsOut,
  type VenueOut,
} from "./state";
import { TeamPicker } from "./TeamPicker";
import { TEAM_BY_CODE } from "./teams";
import { TossCoin } from "./TossCoin";
import {
  usePrediction,
  useRecommendedImpact,
  type PostFn,
  type PredictOut,
  type RecommendOut,
} from "./usePrediction";
import { VenueStrip } from "./VenueStrip";
import { WhyBars } from "./WhyBars";

export type GetFn = (path: string) => Promise<unknown>;

/**
 * Renders the ground. Return null to get the 2D field; `ctx.fallback` is that
 * field, for a slot that wants to place it alongside its own controls.
 */
export type GroundSlot = (ctx: GroundSlotContext) => ReactNode;

export type MatchData = { squads: SquadsOut; venues: VenueOut[] };

export type MatchScreenProps = {
  groundSlot?: GroundSlot;
  get?: GetFn;
  post?: PostFn<unknown>;
  /** Squads and venues already fetched on the server: painted at once, no client fetch. */
  initialData?: MatchData | null;
};

export function MatchScreen({
  groundSlot,
  get = apiGet,
  post = apiPost,
  initialData = null,
}: MatchScreenProps) {
  const [data, setData] = useState<MatchData | null>(initialData);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);

  const retry = useCallback(() => {
    setLoadError(null);
    setAttempt((n) => n + 1);
  }, []);

  useEffect(() => {
    // The server already supplied the data; only a retry (attempt > 0) refetches.
    if (initialData && attempt === 0) return;
    let cancelled = false;

    Promise.all([get("/squads"), get("/venues")])
      .then(([squads, venues]) => {
        if (cancelled) return;
        setLoadError(null);
        setData({
          squads: squads as SquadsOut,
          venues: venues as VenueOut[],
        });
      })
      .catch(() => {
        if (cancelled) return;
        setLoadError(
          "Couldn't load squads and venues. Check that the API is running and try again.",
        );
      });

    return () => {
      cancelled = true;
    };
  }, [get, attempt, initialData]);

  if (loadError) {
    return (
      <section className="mx-auto flex max-w-md flex-col items-center gap-4 rounded-2xl bg-[#1F3B4D] p-6 text-center text-white shadow-md">
        <h1 className="sr-only">Match</h1>
        <p role="alert" className="text-base font-bold">
          {loadError}
        </p>
        <button
          type="button"
          onClick={retry}
          className="card-focus inline-flex min-h-[44px] cursor-pointer items-center justify-center rounded-xl bg-[#D3BC8A] px-5 text-sm font-extrabold text-[#111111] hover:bg-[#e1cfa6]"
        >
          Try again
        </button>
      </section>
    );
  }

  if (!data) {
    return (
      <section className="mx-auto max-w-md rounded-2xl bg-[#1F3B4D] p-6 text-center text-white shadow-md">
        <h1 className="sr-only">Match</h1>
        <p role="status" className="text-base font-bold">
          Loading squads…
        </p>
      </section>
    );
  }

  return (
    <MatchScreenLoaded
      squads={data.squads}
      venues={data.venues}
      groundSlot={groundSlot}
      post={post}
    />
  );
}

type MatchScreenLoadedProps = {
  squads: SquadsOut;
  venues: VenueOut[];
  groundSlot?: GroundSlot;
  post: PostFn<unknown>;
};

function MatchScreenLoaded({
  squads,
  venues,
  groundSlot,
  post,
}: MatchScreenLoadedProps) {
  const tossTextId = useId();
  const [state, setState] = useState<MatchState>(() =>
    initialState(squads, venues),
  );
  const [activeDeckTeam, setActiveDeckTeam] = useState<string>(
    () => initialState(squads, venues).team1,
  );
  const [venueLoaded, setVenueLoaded] = useState<{
    key: string;
    data: VenueData | null;
  } | null>(null);

  const prediction = usePrediction(state, post as PostFn<PredictOut>);
  const recommendedImpact = useRecommendedImpact(
    state,
    activeDeckTeam,
    post as PostFn<RecommendOut>,
  );

  const selectedVenue = venues.find((v) => v.key === state.venueKey);

  // Load venue geometry whenever the venue changes; both the 2D field and the 3D ground use it
  useEffect(() => {
    if (!selectedVenue) return;

    const controller = new AbortController();
    const key = selectedVenue.key;
    loadVenue(selectedVenue, { signal: controller.signal }).then((loaded) => {
      if (!controller.signal.aborted) {
        setVenueLoaded({ key, data: loaded });
      }
    });

    return () => {
      controller.abort();
    };
  }, [selectedVenue]);

  const venueData =
    selectedVenue && venueLoaded?.key === selectedVenue.key
      ? venueLoaded.data
      : null;

  function dispatch(action: MatchAction): string | undefined {
    const res = reduce(state, action, squads);
    if (res.error) return res.error;
    setState(res.state);
    if (
      action.type === "setTeams" &&
      activeDeckTeam !== res.state.team1 &&
      activeDeckTeam !== res.state.team2
    ) {
      setActiveDeckTeam(res.state.team1);
    }
    return undefined;
  }

  const teamCodes = Object.keys(squads.teams);
  const t1Meta = TEAM_BY_CODE[state.team1];
  const t2Meta = TEAM_BY_CODE[state.team2];
  const fieldingCode = fieldingTeam(state);
  const fieldingMeta = TEAM_BY_CODE[fieldingCode];
  const battingMeta = TEAM_BY_CODE[fieldingCode === state.team1 ? state.team2 : state.team1];
  const fieldingXi = state.xi[fieldingCode] ?? [];

  // A result belongs to the matchup it was computed for. After a team change the old number
  // must not show (or be announced) under the new names, so it stays pending until the new one lands.
  const result =
    prediction.result &&
    prediction.resultTeams?.team1 === state.team1 &&
    prediction.resultTeams?.team2 === state.team2
      ? prediction.result
      : undefined;

  // 0 is team1's end, 1 is team2's end; before first result, ballT = 0.5
  const ballT = result ? 1 - result.t1_prob : 0.5;

  const deckTeamCode =
    activeDeckTeam === state.team1 || activeDeckTeam === state.team2
      ? activeDeckTeam
      : state.team1;
  const deckTeam = squads.teams[deckTeamCode];

  const field2d = (
    <Field2D
      venue={venueData}
      fielders={fieldingXi}
      ballT={ballT}
      team1Code={state.team1}
      team2Code={state.team2}
      team1Color={t1Meta?.primary}
      team1TextColor={t1Meta?.text}
      team2Color={t2Meta?.primary}
      team2TextColor={t2Meta?.text}
      fieldingTeamCode={fieldingCode}
      fieldingColor={fieldingMeta?.primary}
      fieldingTextColor={fieldingMeta?.text}
      venueLabel={selectedVenue?.label}
    />
  );

  return (
    <section className="flex flex-col gap-4">
      <h1 className="sr-only">Match</h1>

      <TeamPicker
        teamCodes={teamCodes}
        team1={state.team1}
        team2={state.team2}
        onChange={(team1, team2) =>
          dispatch({ type: "setTeams", team1, team2 })
        }
      />

      <ScoreBar
        team1={state.team1}
        team2={state.team2}
        t1Prob={result?.t1_prob}
        venueLabel={selectedVenue?.label ?? state.venueKey}
        venueCity={selectedVenue?.city}
        loading={prediction.loading}
        warnings={result?.warnings ?? []}
      />

      <StaleBanner
        stale={prediction.stale}
        message={
          // "Showing the last result" would be untrue when no result is shown for this matchup.
          !result && prediction.error === STALE_PREDICTION
            ? PREDICTION_UNREACHABLE
            : prediction.error
        }
      />

      <SaveButton
        setup={toPredictBody(state)}
        result={result}
        stale={prediction.stale}
        loading={prediction.loading || !prediction.settled}
        post={post}
      />

      <VenueStrip
        venues={venues}
        selectedKey={state.venueKey}
        onSelect={(venueKey) => dispatch({ type: "setVenue", venueKey })}
      />

      {/* Mobile-first single column; 2 columns at >= 768px (md:) */}
      <div className="flex flex-col gap-4 md:grid md:grid-cols-12 md:items-start md:gap-6">
        {/* Ground, toss controls & model explanation */}
        <div className="flex min-w-0 flex-col gap-4 md:col-span-5">
          <div className="relative">
            {groundSlot?.({
              venueKey: state.venueKey,
              venue: venueData,
              fieldingXI: fieldingXi,
              ballT,
              fallback: field2d,
              fieldingColor: fieldingMeta?.primary,
              battingColor: battingMeta?.primary,
            }) ?? field2d}

            <div className="absolute top-3 left-3 z-10">
              <TossCoin
                winner={state.toss.winner}
                onFlip={() => dispatch({ type: "flipToss" })}
              />
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 rounded-2xl bg-[#143524]/90 px-4 py-3 text-sm font-bold text-white shadow-sm">
            <span id={tossTextId}>
              {state.toss.winner} won the toss and chose to
            </span>
            <DecisionToggle
              decision={state.toss.decision}
              labelledBy={tossTextId}
              onChange={(decision) =>
                dispatch({ type: "setDecision", decision })
              }
            />
          </div>

          <WhyBars
            factors={result?.factors ?? []}
            team1Code={state.team1}
            team2Code={state.team2}
          />
        </div>

        {/* Squad Deck */}
        <div className="flex min-w-0 flex-col gap-3 md:col-span-7">
          <div
            role="tablist"
            aria-label="Squad decks"
            className="grid grid-cols-2 gap-2"
          >
            {[state.team1, state.team2].map((code) => {
              const active = code === deckTeamCode;
              const meta = TEAM_BY_CODE[code];
              return (
                <button
                  key={code}
                  type="button"
                  role="tab"
                  aria-selected={active}
                  onClick={() => setActiveDeckTeam(code)}
                  className={[
                    "inline-flex min-h-[44px] cursor-pointer items-center justify-center gap-2 rounded-xl border-2 px-4 text-sm font-extrabold transition-colors",
                    active
                      ? "border-white bg-[#1F3B4D] text-white shadow-sm"
                      : "border-white/30 bg-[#143524]/75 text-white/85 hover:bg-[#143524]",
                  ].join(" ")}
                >
                  {meta && (
                    <span
                      aria-hidden="true"
                      className="size-3 rounded-full border border-white/60"
                      style={{ backgroundColor: meta.primary }}
                    />
                  )}
                  <span>{code} Squad</span>
                </button>
              );
            })}
          </div>

          {deckTeam && (
            <Deck
              key={`${deckTeamCode}:${state.team1}:${state.team2}`}
              teamCode={deckTeamCode}
              team={deckTeam}
              xi={state.xi[deckTeamCode] ?? []}
              impactPlayer={state.impact[deckTeamCode] ?? null}
              recommendedImpact={recommendedImpact}
              onSwap={(outPlayer, inPlayer) =>
                dispatch({
                  type: "swap",
                  team: deckTeamCode,
                  out: outPlayer,
                  in: inPlayer,
                })
              }
              onSetImpact={(name) =>
                dispatch({
                  type: "setImpact",
                  team: deckTeamCode,
                  name,
                })
              }
            />
          )}
        </div>
      </div>

      <LiveRegion
        team1Name={squads.teams[state.team1]?.name ?? t1Meta?.name ?? state.team1}
        team2Name={squads.teams[state.team2]?.name ?? t2Meta?.name ?? state.team2}
        t1Prob={result?.t1_prob}
      />
    </section>
  );
}
