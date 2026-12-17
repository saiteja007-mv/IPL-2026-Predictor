import { act, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { components } from "@/lib/api-types";
import { ApiError } from "@/lib/api";
import {
  PREDICTION_RATE_LIMITED,
  PREDICTION_REFUSED,
  STALE_PREDICTION,
} from "./copy";
import type { MatchState } from "./state";
import {
  REQUEST_TIMEOUT_MS,
  usePrediction,
  useRecommendedImpact,
  type PostFn,
} from "./usePrediction";

type PredictOut = components["schemas"]["PredictOut"];
type RecommendOut = components["schemas"]["RecommendOut"];

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function makeState(overrides: Partial<MatchState> = {}): MatchState {
  return {
    team1: "MI",
    team2: "CSK",
    venueKey: "wankhede",
    toss: { winner: "MI", decision: "bat" },
    xi: {
      MI: [
        "MI-1",
        "MI-2",
        "MI-3",
        "MI-4",
        "MI-5",
        "MI-6",
        "MI-7",
        "MI-8",
        "MI-9",
        "MI-10",
        "MI-11",
      ],
      CSK: [
        "CSK-1",
        "CSK-2",
        "CSK-3",
        "CSK-4",
        "CSK-5",
        "CSK-6",
        "CSK-7",
        "CSK-8",
        "CSK-9",
        "CSK-10",
        "CSK-11",
      ],
    },
    impact: { MI: null, CSK: null },
    ...overrides,
  };
}

function makePredictOut(t1Prob: number): PredictOut {
  return {
    t1_prob: t1Prob,
    t2_prob: Number((1 - t1Prob).toFixed(4)),
    factors: [],
    impact: { team1: null, team2: null },
    effective_xi: { team1: [], team2: [] },
    unknown: { team1: [], team2: [] },
    warnings: [],
  };
}

beforeEach(() => {
  vi.useFakeTimers();
});

afterEach(() => {
  vi.useRealTimers();
});

describe("usePrediction", () => {
  it("five changes inside 200 ms send one request, 250 ms after the last change", async () => {
    const res = makePredictOut(0.62);
    const post = vi.fn<PostFn<PredictOut>>().mockResolvedValue(res);

    const { result, rerender } = renderHook(
      ({ state }) => usePrediction(state, post),
      { initialProps: { state: makeState({ venueKey: "v0" }) } },
    );

    const venues = ["v1", "v2", "v3", "v4", "v5"];
    for (const venueKey of venues) {
      await act(async () => {
        vi.advanceTimersByTime(40);
      });
      rerender({ state: makeState({ venueKey }) });
    }

    // 249 ms after the last change: still debouncing
    await act(async () => {
      vi.advanceTimersByTime(249);
    });
    expect(post).toHaveBeenCalledTimes(0);

    // At 250 ms after the last change: fires once with the final venue
    await act(async () => {
      vi.advanceTimersByTime(1);
    });
    expect(post).toHaveBeenCalledTimes(1);
    expect(post).toHaveBeenCalledWith(
      "/predict",
      expect.objectContaining({ venue_key: "v5" }),
      expect.objectContaining({ signal: expect.any(AbortSignal) }),
    );
    expect(result.current.result).toEqual(res);
    expect(result.current.stale).toBe(false);
    expect(result.current.error).toBeUndefined();
    expect(result.current.loading).toBe(false);
  });

  it("is not settled from the moment the setup changes until its own result arrives", async () => {
    const r1 = makePredictOut(0.6);
    const r2 = makePredictOut(0.4);
    const post = vi
      .fn<PostFn<PredictOut>>()
      .mockResolvedValueOnce(r1)
      .mockResolvedValueOnce(r2);
    const { result, rerender } = renderHook(
      ({ state }) => usePrediction(state, post),
      { initialProps: { state: makeState({ venueKey: "v0" }) } },
    );
    expect(result.current.settled).toBe(false);
    await act(async () => {
      vi.advanceTimersByTime(250);
    });
    expect(result.current.settled).toBe(true);

    rerender({ state: makeState({ venueKey: "v1" }) });
    // old result still shown, but it belongs to the old setup
    expect(result.current.result).toEqual(r1);
    expect(result.current.settled).toBe(false);

    await act(async () => {
      vi.advanceTimersByTime(250);
    });
    expect(result.current.result).toEqual(r2);
    expect(result.current.settled).toBe(true);
  });

  it("aborts the in-flight request when a newer change starts", async () => {
    const signals: AbortSignal[] = [];
    const d1 = deferred<PredictOut>();
    const d2 = deferred<PredictOut>();
    const post = vi
      .fn<PostFn<PredictOut>>()
      .mockImplementation((_path, _body, opts) => {
      if (opts?.signal) signals.push(opts.signal);
      return signals.length === 1 ? d1.promise : d2.promise;
    });

    const { rerender } = renderHook(
      ({ state }) => usePrediction(state, post),
      { initialProps: { state: makeState({ venueKey: "wankhede" }) } },
    );

    await act(async () => {
      vi.advanceTimersByTime(250);
    });
    expect(signals).toHaveLength(1);
    expect(signals[0].aborted).toBe(false);

    rerender({ state: makeState({ venueKey: "chepauk" }) });
    await act(async () => {
      vi.advanceTimersByTime(250);
    });
    expect(signals).toHaveLength(2);
    expect(signals[0].aborted).toBe(true);
    expect(signals[1].aborted).toBe(false);
  });

  it("a late older response never overwrites a newer one", async () => {
    const d1 = deferred<PredictOut>();
    const d2 = deferred<PredictOut>();
    const r1 = makePredictOut(0.41);
    const r2 = makePredictOut(0.73);
    const post = vi
      .fn<PostFn<PredictOut>>()
      .mockReturnValueOnce(d1.promise)
      .mockReturnValueOnce(d2.promise);

    const { result, rerender } = renderHook(
      ({ state }) => usePrediction(state, post),
      { initialProps: { state: makeState({ venueKey: "wankhede" }) } },
    );

    // Fire request #1
    await act(async () => {
      vi.advanceTimersByTime(250);
    });
    expect(post).toHaveBeenCalledTimes(1);

    // Change state and fire request #2 while #1 is still unresolved
    rerender({ state: makeState({ venueKey: "chepauk" }) });
    await act(async () => {
      vi.advanceTimersByTime(250);
    });
    expect(post).toHaveBeenCalledTimes(2);

    // Resolve #2 first, then #1
    await act(async () => {
      d2.resolve(r2);
      await Promise.resolve();
    });
    expect(result.current.result).toEqual(r2);

    await act(async () => {
      d1.resolve(r1);
      await Promise.resolve();
    });
    expect(result.current.result).toEqual(r2);
    expect(result.current.stale).toBe(false);
  });

  it("failure keeps last result and marks it stale, then clears stale on recovery", async () => {
    const r1 = makePredictOut(0.58);
    const r3 = makePredictOut(0.66);
    const post = vi
      .fn<PostFn<PredictOut>>()
      .mockResolvedValueOnce(r1)
      .mockRejectedValueOnce(new Error("Network offline"))
      .mockResolvedValueOnce(r3);

    const { result, rerender } = renderHook(
      ({ state }) => usePrediction(state, post),
      { initialProps: { state: makeState({ venueKey: "wankhede" }) } },
    );

    // #1 succeeds
    await act(async () => {
      vi.advanceTimersByTime(250);
    });
    expect(result.current.result).toEqual(r1);
    expect(result.current.stale).toBe(false);
    expect(result.current.error).toBeUndefined();

    // #2 fails
    rerender({ state: makeState({ venueKey: "chepauk" }) });
    await act(async () => {
      vi.advanceTimersByTime(250);
    });
    expect(result.current.result).toEqual(r1);
    expect(result.current.stale).toBe(true);
    expect(result.current.error).toBe(STALE_PREDICTION);
    expect(result.current.loading).toBe(false);

    // #3 succeeds and clears stale
    rerender({ state: makeState({ venueKey: "chinnaswamy" }) });
    await act(async () => {
      vi.advanceTimersByTime(250);
    });
    expect(result.current.result).toEqual(r3);
    expect(result.current.stale).toBe(false);
    expect(result.current.error).toBeUndefined();
    expect(result.current.loading).toBe(false);
  });

  it("a request slower than the timeout marks the result stale and keeps the debounce working", async () => {
    const r1 = makePredictOut(0.58);
    const r3 = makePredictOut(0.66);
    const hang = deferred<PredictOut>();
    let signal: AbortSignal | undefined;
    const post = vi
      .fn<PostFn<PredictOut>>()
      .mockResolvedValueOnce(r1)
      .mockImplementationOnce((_p, _b, opts) => {
        signal = opts?.signal;
        return hang.promise; // never answers
      })
      .mockResolvedValueOnce(r3);

    const { result, rerender } = renderHook(
      ({ state }) => usePrediction(state, post),
      { initialProps: { state: makeState({ venueKey: "wankhede" }) } },
    );
    await act(async () => {
      vi.advanceTimersByTime(250);
    });
    expect(result.current.result).toEqual(r1);

    rerender({ state: makeState({ venueKey: "chepauk" }) });
    await act(async () => {
      vi.advanceTimersByTime(250);
    });
    expect(result.current.loading).toBe(true);
    expect(result.current.stale).toBe(false);

    await act(async () => {
      vi.advanceTimersByTime(REQUEST_TIMEOUT_MS - 1);
    });
    expect(result.current.stale).toBe(false);

    await act(async () => {
      vi.advanceTimersByTime(1);
    });
    expect(signal?.aborted).toBe(true);
    expect(result.current.stale).toBe(true);
    expect(result.current.error).toBe(STALE_PREDICTION);
    expect(result.current.loading).toBe(false);
    expect(result.current.settled).toBe(false);
    expect(result.current.result).toEqual(r1);

    // a new change still goes out after the usual debounce and clears the banner
    rerender({ state: makeState({ venueKey: "chinnaswamy" }) });
    await act(async () => {
      vi.advanceTimersByTime(250);
    });
    expect(result.current.result).toEqual(r3);
    expect(result.current.stale).toBe(false);
  });

  it("a quick answer cancels its timeout", async () => {
    const post = vi.fn<PostFn<PredictOut>>().mockResolvedValue(makePredictOut(0.6));
    const { result } = renderHook(() => usePrediction(makeState(), post));
    await act(async () => {
      vi.advanceTimersByTime(250);
    });
    await act(async () => {
      vi.advanceTimersByTime(REQUEST_TIMEOUT_MS * 2);
    });
    expect(result.current.stale).toBe(false);
    expect(result.current.error).toBeUndefined();
  });

  it("a 429 and a 422 show their own message, not 'can't reach the server'", async () => {
    const post = vi
      .fn<PostFn<PredictOut>>()
      .mockRejectedValueOnce(new ApiError(429, "Too Many Requests"))
      .mockRejectedValueOnce(new ApiError(422, [{ field: "team1_xi", message: "x" }]));
    const { result, rerender } = renderHook(
      ({ state }) => usePrediction(state, post),
      { initialProps: { state: makeState({ venueKey: "a" }) } },
    );
    await act(async () => {
      vi.advanceTimersByTime(250);
    });
    expect(result.current.error).toBe(PREDICTION_RATE_LIMITED);
    expect(result.current.error).not.toBe(STALE_PREDICTION);

    rerender({ state: makeState({ venueKey: "b" }) });
    await act(async () => {
      vi.advanceTimersByTime(250);
    });
    expect(result.current.error).toBe(PREDICTION_REFUSED);
  });

  it("reports the teams a result belongs to", async () => {
    const post = vi.fn<PostFn<PredictOut>>().mockResolvedValue(makePredictOut(0.6));
    const { result } = renderHook(() => usePrediction(makeState(), post));
    expect(result.current.resultTeams).toBeUndefined();
    await act(async () => {
      vi.advanceTimersByTime(250);
    });
    expect(result.current.resultTeams).toEqual({ team1: "MI", team2: "CSK" });
  });

  it("does not treat an AbortError as a failure", async () => {
    const r1 = makePredictOut(0.55);
    const abortErr = new DOMException("The operation was aborted.", "AbortError");
    const post = vi
      .fn<PostFn<PredictOut>>()
      .mockResolvedValueOnce(r1)
      .mockRejectedValueOnce(abortErr);

    const { result, rerender } = renderHook(
      ({ state }) => usePrediction(state, post),
      { initialProps: { state: makeState({ venueKey: "wankhede" }) } },
    );

    await act(async () => {
      vi.advanceTimersByTime(250);
    });
    expect(result.current.result).toEqual(r1);

    rerender({ state: makeState({ venueKey: "chepauk" }) });
    await act(async () => {
      vi.advanceTimersByTime(250);
    });

    expect(result.current.result).toEqual(r1);
    expect(result.current.stale).toBe(false);
    expect(result.current.error).toBeUndefined();
    expect(result.current.loading).toBe(false);
  });

  it("with an inline fetcher re-created every render, sends one request per change after 250 ms and does not loop", async () => {
    const d1 = deferred<PredictOut>();
    const r1 = makePredictOut(0.61);
    const r2 = makePredictOut(0.54);
    const signals: AbortSignal[] = [];
    const spy = vi
      .fn<PostFn<PredictOut>>()
      .mockImplementationOnce((_path, _body, opts) => {
        if (opts?.signal) signals.push(opts.signal);
        return d1.promise;
      })
      .mockResolvedValueOnce(r2);

    const { result, rerender } = renderHook(
      ({ state }) =>
        usePrediction(state, (path, body, opts) => spy(path, body, opts)),
      { initialProps: { state: makeState({ venueKey: "wankhede" }) } },
    );

    await act(async () => {
      vi.advanceTimersByTime(250);
    });
    expect(spy).toHaveBeenCalledTimes(1);
    expect(result.current.loading).toBe(true);
    expect(signals[0].aborted).toBe(false);

    // Waiting well past 250 ms while in flight does not re-trigger
    await act(async () => {
      vi.advanceTimersByTime(1000);
    });
    expect(spy).toHaveBeenCalledTimes(1);
    expect(signals[0].aborted).toBe(false);

    // Resolving updates state and does not trigger another request
    await act(async () => {
      d1.resolve(r1);
      await Promise.resolve();
    });
    expect(result.current.result).toEqual(r1);
    expect(result.current.loading).toBe(false);

    await act(async () => {
      vi.advanceTimersByTime(1000);
    });
    expect(spy).toHaveBeenCalledTimes(1);

    // A genuine state change sends one more request after 250 ms and stops
    rerender({ state: makeState({ venueKey: "chepauk" }) });
    await act(async () => {
      vi.advanceTimersByTime(250);
    });
    expect(spy).toHaveBeenCalledTimes(2);
    expect(result.current.result).toEqual(r2);

    await act(async () => {
      vi.advanceTimersByTime(1000);
    });
    expect(spy).toHaveBeenCalledTimes(2);
  });

  it("unmount during debounce sends no request; unmount during a flight aborts it and sets no state", async () => {
    // Unmount during debounce
    const postDebounce = vi.fn<PostFn<PredictOut>>();
    const first = renderHook(
      ({ state }) => usePrediction(state, postDebounce),
      { initialProps: { state: makeState() } },
    );

    await act(async () => {
      vi.advanceTimersByTime(100);
    });
    first.unmount();

    await act(async () => {
      vi.advanceTimersByTime(1000);
    });
    expect(postDebounce).toHaveBeenCalledTimes(0);

    // Unmount during an in-flight request
    const d = deferred<PredictOut>();
    const signals: AbortSignal[] = [];
    const postFlight = vi
      .fn<PostFn<PredictOut>>()
      .mockImplementation((_path, _body, opts) => {
        if (opts?.signal) signals.push(opts.signal);
        return d.promise;
      });
    const errorSpy = vi.spyOn(console, "error").mockImplementation(() => {});

    try {
      const second = renderHook(
        ({ state }) => usePrediction(state, postFlight),
        { initialProps: { state: makeState() } },
      );

      await act(async () => {
        vi.advanceTimersByTime(250);
      });
      expect(postFlight).toHaveBeenCalledTimes(1);
      expect(signals).toHaveLength(1);
      expect(signals[0].aborted).toBe(false);
      const snapshotBeforeUnmount = second.result.current;

      second.unmount();
      expect(signals[0].aborted).toBe(true);

      await act(async () => {
        d.resolve(makePredictOut(0.88));
        await Promise.resolve();
      });
      expect(second.result.current).toBe(snapshotBeforeUnmount);
      expect(errorSpy).not.toHaveBeenCalled();
    } finally {
      errorSpy.mockRestore();
    }
  });
});

describe("useRecommendedImpact", () => {
  it("recommended impact follows the XI and toss, and ignores unrelated changes", async () => {
    const post = vi
      .fn<PostFn<RecommendOut>>()
      .mockResolvedValueOnce({ player: "Karn Sharma" })
      .mockResolvedValueOnce({ player: "Robin Minz" })
      .mockResolvedValueOnce({ player: "Reece Topley" });

    const s0 = makeState();
    const { result, rerender } = renderHook(
      ({ state }) => useRecommendedImpact(state, "MI", post),
      { initialProps: { state: s0 } },
    );

    expect(result.current).toBeNull();

    // Debounced 250 ms
    await act(async () => {
      vi.advanceTimersByTime(250);
    });
    expect(post).toHaveBeenCalledTimes(1);
    expect(post).toHaveBeenLastCalledWith(
      "/recommend-impact",
      { team: "MI", xi: s0.xi.MI, bats_first: true },
      expect.objectContaining({ signal: expect.any(AbortSignal) }),
    );
    expect(result.current).toBe("Karn Sharma");

    // Unrelated change (venue + CSK XI) does NOT refetch MI recommendation
    const sUnrelated = makeState({
      venueKey: "chepauk",
      xi: {
        MI: [...s0.xi.MI],
        CSK: [...s0.xi.CSK.slice(0, 10), "CSK-12"],
      },
    });
    rerender({ state: sUnrelated });
    await act(async () => {
      vi.advanceTimersByTime(300);
    });
    expect(post).toHaveBeenCalledTimes(1);

    // Changing MI's XI triggers a refetch
    const sSwapped = makeState({
      xi: {
        MI: [...s0.xi.MI.slice(0, 10), "MI-12"],
        CSK: [...s0.xi.CSK],
      },
    });
    rerender({ state: sSwapped });
    await act(async () => {
      vi.advanceTimersByTime(250);
    });
    expect(post).toHaveBeenCalledTimes(2);
    expect(post).toHaveBeenLastCalledWith(
      "/recommend-impact",
      { team: "MI", xi: sSwapped.xi.MI, bats_first: true },
      expect.objectContaining({ signal: expect.any(AbortSignal) }),
    );
    expect(result.current).toBe("Robin Minz");

    // Changing toss so MI fields (bats_first becomes false) triggers a refetch
    const sTossFlipped = makeState({
      toss: { winner: "MI", decision: "field" },
      xi: sSwapped.xi,
    });
    rerender({ state: sTossFlipped });
    await act(async () => {
      vi.advanceTimersByTime(250);
    });
    expect(post).toHaveBeenCalledTimes(3);
    expect(post).toHaveBeenLastCalledWith(
      "/recommend-impact",
      { team: "MI", xi: sSwapped.xi.MI, bats_first: false },
      expect.objectContaining({ signal: expect.any(AbortSignal) }),
    );
    expect(result.current).toBe("Reece Topley");
  });

  it("ignores a late older recommendation response", async () => {
    const d1 = deferred<RecommendOut>();
    const d2 = deferred<RecommendOut>();
    const post = vi
      .fn<PostFn<RecommendOut>>()
      .mockReturnValueOnce(d1.promise)
      .mockReturnValueOnce(d2.promise);

    const s0 = makeState();
    const { result, rerender } = renderHook(
      ({ state }) => useRecommendedImpact(state, "MI", post),
      { initialProps: { state: s0 } },
    );

    await act(async () => {
      vi.advanceTimersByTime(250);
    });

    rerender({
      state: makeState({ toss: { winner: "MI", decision: "field" } }),
    });
    await act(async () => {
      vi.advanceTimersByTime(250);
    });

    await act(async () => {
      d2.resolve({ player: "Newer Pick" });
      await Promise.resolve();
    });
    expect(result.current).toBe("Newer Pick");

    await act(async () => {
      d1.resolve({ player: "Stale Pick" });
      await Promise.resolve();
    });
    expect(result.current).toBe("Newer Pick");
  });

  it("returns null immediately after the team changes, then the new team's player after it resolves", async () => {
    const dRcb = deferred<RecommendOut>();
    const post = vi
      .fn<PostFn<RecommendOut>>()
      .mockResolvedValueOnce({ player: "Karn Sharma" })
      .mockReturnValueOnce(dRcb.promise);

    const sMi = makeState();
    const sRcb = makeState({
      team1: "RCB",
      toss: { winner: "RCB", decision: "bat" },
      xi: {
        RCB: [
          "RCB-1",
          "RCB-2",
          "RCB-3",
          "RCB-4",
          "RCB-5",
          "RCB-6",
          "RCB-7",
          "RCB-8",
          "RCB-9",
          "RCB-10",
          "RCB-11",
        ],
        CSK: sMi.xi.CSK,
      },
      impact: { RCB: null, CSK: null },
    });

    const { result, rerender } = renderHook(
      ({ state, team }) => useRecommendedImpact(state, team, post),
      { initialProps: { state: sMi, team: "MI" } },
    );

    await act(async () => {
      vi.advanceTimersByTime(250);
    });
    expect(result.current).toBe("Karn Sharma");

    // Team switches MI -> RCB: immediately null before debounce and while in flight
    rerender({ state: sRcb, team: "RCB" });
    expect(result.current).toBeNull();

    await act(async () => {
      vi.advanceTimersByTime(250);
    });
    expect(post).toHaveBeenCalledTimes(2);
    expect(post).toHaveBeenLastCalledWith(
      "/recommend-impact",
      { team: "RCB", xi: sRcb.xi.RCB, bats_first: true },
      expect.objectContaining({ signal: expect.any(AbortSignal) }),
    );
    expect(result.current).toBeNull();

    await act(async () => {
      dRcb.resolve({ player: "Swapnil Singh" });
      await Promise.resolve();
    });
    expect(result.current).toBe("Swapnil Singh");
  });

  it("returns null after a non-abort failure", async () => {
    const post = vi
      .fn<PostFn<RecommendOut>>()
      .mockResolvedValueOnce({ player: "Karn Sharma" })
      .mockRejectedValueOnce(new Error("Service unavailable"));

    const { result, rerender } = renderHook(
      ({ state }) => useRecommendedImpact(state, "MI", post),
      { initialProps: { state: makeState() } },
    );

    await act(async () => {
      vi.advanceTimersByTime(250);
    });
    expect(result.current).toBe("Karn Sharma");

    rerender({
      state: makeState({ toss: { winner: "MI", decision: "field" } }),
    });
    await act(async () => {
      vi.advanceTimersByTime(250);
    });
    expect(result.current).toBeNull();
  });

  it("returns null once its recommended player is swapped into the XI", async () => {
    const dNext = deferred<RecommendOut>();
    const post = vi
      .fn<PostFn<RecommendOut>>()
      .mockResolvedValueOnce({ player: "Karn Sharma" })
      .mockReturnValueOnce(dNext.promise);

    const s0 = makeState();
    const { result, rerender } = renderHook(
      ({ state }) => useRecommendedImpact(state, "MI", post),
      { initialProps: { state: s0 } },
    );

    await act(async () => {
      vi.advanceTimersByTime(250);
    });
    expect(result.current).toBe("Karn Sharma");

    // Swap Karn Sharma into MI's XI -> immediately null before any refetch resolves
    const sWithKarn = makeState({
      xi: {
        MI: [...s0.xi.MI.slice(0, 10), "Karn Sharma"],
        CSK: s0.xi.CSK,
      },
    });
    rerender({ state: sWithKarn });
    expect(result.current).toBeNull();

    await act(async () => {
      vi.advanceTimersByTime(250);
    });
    expect(result.current).toBeNull();

    await act(async () => {
      dNext.resolve({ player: "Robin Minz" });
      await Promise.resolve();
    });
    expect(result.current).toBe("Robin Minz");
  });

  it("unmount during debounce sends no request; unmount during a flight aborts it and sets no state", async () => {
    // Unmount during debounce
    const postDebounce = vi.fn<PostFn<RecommendOut>>();
    const first = renderHook(
      ({ state }) => useRecommendedImpact(state, "MI", postDebounce),
      { initialProps: { state: makeState() } },
    );

    await act(async () => {
      vi.advanceTimersByTime(100);
    });
    first.unmount();

    await act(async () => {
      vi.advanceTimersByTime(1000);
    });
    expect(postDebounce).toHaveBeenCalledTimes(0);

    // Unmount during flight
    const d = deferred<RecommendOut>();
    const signals: AbortSignal[] = [];
    const postFlight = vi
      .fn<PostFn<RecommendOut>>()
      .mockImplementation((_path, _body, opts) => {
        if (opts?.signal) signals.push(opts.signal);
        return d.promise;
      });
    const errorSpy = vi.spyOn(console, "error").mockImplementation(() => {});

    try {
      const second = renderHook(
        ({ state }) => useRecommendedImpact(state, "MI", postFlight),
        { initialProps: { state: makeState() } },
      );

      await act(async () => {
        vi.advanceTimersByTime(250);
      });
      expect(postFlight).toHaveBeenCalledTimes(1);
      expect(signals).toHaveLength(1);
      expect(signals[0].aborted).toBe(false);

      second.unmount();
      expect(signals[0].aborted).toBe(true);

      await act(async () => {
        d.resolve({ player: "Karn Sharma" });
        await Promise.resolve();
      });
      expect(second.result.current).toBeNull();
      expect(errorSpy).not.toHaveBeenCalled();
    } finally {
      errorSpy.mockRestore();
    }
  });
});
