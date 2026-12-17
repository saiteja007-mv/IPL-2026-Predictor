"use client";

import { useState } from "react";
import { SIGN_IN_TO_SAVE, useSession } from "@/auth/useSession";
import { apiPost } from "@/lib/api";
import type { PostFn, PredictOut } from "./usePrediction";
import type { PredictIn } from "./state";

export type SaveButtonProps = {
  setup: PredictIn;
  result?: PredictOut;
  stale: boolean;
  loading: boolean;
  post?: PostFn<unknown>;
};

export function SaveButton({
  setup,
  result,
  stale,
  loading,
  post = apiPost,
}: SaveButtonProps) {
  const { session, openSignIn, describeError } = useSession();
  const [savedKey, setSavedKey] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Saved belongs to this exact setup and result: any change resets it.
  const key = JSON.stringify([setup, result?.t1_prob, result?.t2_prob]);
  const saved = savedKey === key;
  const disabled = !result || stale || loading || saving || saved;

  async function save() {
    if (!result) return;
    if (!session) {
      openSignIn(SIGN_IN_TO_SAVE);
      return;
    }
    setSaving(true);
    setError(null);
    try {
      await post(
        "/history",
        {
          ...setup,
          t1_prob: result.t1_prob,
          t2_prob: result.t2_prob,
          predicted_winner: result.t1_prob >= result.t2_prob ? setup.team1 : setup.team2,
        },
        { token: session.token },
      );
      setSavedKey(key);
    } catch (e) {
      setError(describeError(e));
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="flex flex-wrap items-center gap-3">
      <button
        type="button"
        onClick={save}
        disabled={disabled}
        className="card-focus inline-flex min-h-[44px] cursor-pointer items-center justify-center rounded-xl bg-[#D3BC8A] px-5 text-sm font-extrabold text-[#111111] hover:bg-[#e1cfa6] disabled:cursor-default disabled:opacity-70"
      >
        {saved ? "Saved" : saving ? "Saving…" : "Save prediction"}
      </button>
      <span role="status" className="text-sm font-bold text-white">
        {error}
      </span>
    </div>
  );
}
