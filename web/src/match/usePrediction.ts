"use client";

import { useEffect, useRef, useState } from "react";
import { apiPost } from "@/lib/api";
import type { components } from "@/lib/api-types";
import { STALE_PREDICTION } from "./copy";
import { battingFirstTeam, toPredictBody, type MatchState } from "./state";

export type PredictOut = components["schemas"]["PredictOut"];
export type RecommendIn = components["schemas"]["RecommendIn"];
export type RecommendOut = components["schemas"]["RecommendOut"];

export type PostFn<T = unknown> = (
  path: string,
  body: unknown,
  opts?: { token?: string; signal?: AbortSignal },
) => Promise<T>;

export type PredictionHookState = {
  result?: PredictOut;
  stale: boolean;
  error?: string;
  loading: boolean;
  /** false from the moment the setup changes until its own result arrives */
  settled: boolean;
};

const DEBOUNCE_MS = 250;

function isAbortError(err: unknown, signal: AbortSignal): boolean {
  if (signal.aborted) return true;
  if (err && typeof err === "object" && "name" in err) {
    return (err as { name: unknown }).name === "AbortError";
  }
  return false;
}

export function usePrediction(
  state: MatchState,
  post: PostFn<PredictOut> = apiPost,
): PredictionHookState {
  const [hookState, setHookState] = useState<
    Omit<PredictionHookState, "settled"> & { resultKey: string | null }
  >({
    stale: false,
    loading: false,
    resultKey: null,
  });

  const seqRef = useRef(0);
  const abortRef = useRef<AbortController | null>(null);
  const postRef = useRef(post);
  useEffect(() => {
    postRef.current = post;
  }, [post]);

  const bodyKey = JSON.stringify(toPredictBody(state));

  useEffect(() => {
    const timer = setTimeout(() => {
      abortRef.current?.abort();
      const controller = new AbortController();
      abortRef.current = controller;
      const seq = ++seqRef.current;

      setHookState((prev) => (prev.loading ? prev : { ...prev, loading: true }));

      postRef
        .current("/predict", JSON.parse(bodyKey), {
          signal: controller.signal,
        })
        .then((res) => {
          if (seq !== seqRef.current) return;
          setHookState({
            result: res,
            stale: false,
            error: undefined,
            loading: false,
            resultKey: bodyKey,
          });
        })
        .catch((err: unknown) => {
          if (seq !== seqRef.current) return;
          if (isAbortError(err, controller.signal)) {
            setHookState((prev) =>
              prev.loading ? { ...prev, loading: false } : prev,
            );
            return;
          }
          setHookState((prev) => ({
            result: prev.result,
            stale: true,
            error: STALE_PREDICTION,
            loading: false,
            resultKey: prev.resultKey,
          }));
        });
    }, DEBOUNCE_MS);

    return () => {
      clearTimeout(timer);
      abortRef.current?.abort();
      abortRef.current = null;
      seqRef.current += 1;
    };
  }, [bodyKey]);

  const { resultKey, ...rest } = hookState;
  return { ...rest, settled: resultKey === bodyKey };
}

export function useRecommendedImpact(
  state: MatchState,
  team: string,
  post: PostFn<RecommendOut> = apiPost,
): string | null {
  const [recommended, setRecommended] = useState<{
    team: string;
    player: string;
  } | null>(null);

  const seqRef = useRef(0);
  const abortRef = useRef<AbortController | null>(null);
  const postRef = useRef(post);
  useEffect(() => {
    postRef.current = post;
  }, [post]);

  const xi = state.xi[team];
  const batsFirst = battingFirstTeam(state) === team;
  const bodyKey =
    xi && xi.length > 0
      ? JSON.stringify({
          team,
          xi,
          bats_first: batsFirst,
        } satisfies RecommendIn)
      : null;

  useEffect(() => {
    if (!bodyKey) return;

    const timer = setTimeout(() => {
      abortRef.current?.abort();
      const controller = new AbortController();
      abortRef.current = controller;
      const seq = ++seqRef.current;
      const body = JSON.parse(bodyKey) as RecommendIn;

      postRef
        .current("/recommend-impact", body, {
          signal: controller.signal,
        })
        .then((res) => {
          if (seq !== seqRef.current) return;
          setRecommended(
            res.player ? { team: body.team, player: res.player } : null,
          );
        })
        .catch((err: unknown) => {
          if (seq !== seqRef.current) return;
          if (isAbortError(err, controller.signal)) return;
          setRecommended(null);
        });
    }, DEBOUNCE_MS);

    return () => {
      clearTimeout(timer);
      abortRef.current?.abort();
      abortRef.current = null;
      seqRef.current += 1;
    };
  }, [bodyKey]);

  if (
    !bodyKey ||
    !xi ||
    !recommended ||
    recommended.team !== team ||
    xi.includes(recommended.player)
  ) {
    return null;
  }

  return recommended.player;
}
