import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";

import { AuthProvider } from "@/auth/AuthProvider";
import { fakeSupabase } from "@/auth/fakeSupabase";
import { ApiError } from "@/lib/api";
import { getSupabase } from "@/lib/supabase";
import { SaveButton } from "./SaveButton";
import type { PostFn, PredictOut } from "./usePrediction";
import type { PredictIn } from "./state";

vi.mock("@/lib/supabase", () => ({ getSupabase: vi.fn() }));

const SETUP: PredictIn = {
  team1: "MI",
  team2: "CSK",
  venue_key: "wankhede",
  toss_winner: "MI",
  toss_decision: "bat",
  team1_xi: ["A"],
  team2_xi: ["B"],
  team1_impact: null,
  team2_impact: null,
};
const RESULT = { t1_prob: 0.62, t2_prob: 0.38 } as PredictOut;

function mount(post: PostFn<unknown>, setup: PredictIn = SETUP) {
  return render(
    <AuthProvider>
      <SaveButton
        setup={setup}
        result={RESULT}
        stale={false}
        loading={false}
        post={post}
      />
    </AuthProvider>,
  );
}

beforeEach(() => vi.mocked(getSupabase).mockReset());
afterEach(() => vi.restoreAllMocks());

describe("SaveButton", () => {
  it("guest Save opens sign-in with the save message", async () => {
    vi.mocked(getSupabase).mockReturnValue(fakeSupabase(null).client as never);
    const post = vi.fn();
    mount(post);
    fireEvent.click(await screen.findByRole("button", { name: "Save prediction" }));
    expect(await screen.findByRole("dialog")).toHaveTextContent(
      "Sign in to save predictions.",
    );
    expect(post).not.toHaveBeenCalled();
  });

  it("expired session signs out and asks to sign in again", async () => {
    const fake = fakeSupabase({ email: "a@example.test" });
    vi.mocked(getSupabase).mockReturnValue(fake.client as never);
    const post = vi
      .fn()
      .mockRejectedValue(new ApiError(401, "session_expired"));
    mount(post);
    const btn = await screen.findByRole("button", { name: "Save prediction" });
    await waitFor(() => expect(btn).toBeEnabled());
    fireEvent.click(btn);
    expect(await screen.findByRole("dialog")).toHaveTextContent(
      "Your session expired. Sign in again.",
    );
    expect(fake.auth.signOut).toHaveBeenCalled();
  });

  it("signed-in Save posts the current setup and shows Saved", async () => {
    vi.mocked(getSupabase).mockReturnValue(
      fakeSupabase({ email: "a@example.test" }).client as never,
    );
    const post = vi.fn().mockResolvedValue({ id: 1 });
    const view = mount(post);
    fireEvent.click(await screen.findByRole("button", { name: "Save prediction" }));
    expect(post).toHaveBeenCalledWith(
      "/history",
      expect.objectContaining({
        team1: "MI",
        team2: "CSK",
        venue_key: "wankhede",
        t1_prob: 0.62,
        t2_prob: 0.38,
        predicted_winner: "MI",
      }),
      { token: "tok" },
    );
    expect(await screen.findByRole("button", { name: "Saved" })).toBeInTheDocument();

    // a changed setup resets Saved back to Save prediction
    view.rerender(
      <AuthProvider>
        <SaveButton
          setup={{ ...SETUP, toss_decision: "field" }}
          result={RESULT}
          stale={false}
          loading={false}
          post={post}
        />
      </AuthProvider>,
    );
    expect(
      await screen.findByRole("button", { name: "Save prediction" }),
    ).toBeInTheDocument();
  });
});
