import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";

import { AuthProvider } from "@/auth/AuthProvider";
import { useSession } from "@/auth/useSession";
import { fakeSupabase } from "@/auth/fakeSupabase";
import { ApiError } from "@/lib/api";
import { getSupabase } from "@/lib/supabase";
import { SaveButton } from "./SaveButton";
import type { PostFn, PredictOut } from "./usePrediction";
import type { PredictIn } from "./state";

vi.mock("@/lib/supabase", () => {
  const getSupabase = vi.fn();
  return { getSupabase, isSupabaseConfigured: () => getSupabase() !== null };
});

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

function Who() {
  const { session, ready } = useSession();
  return <p>{ready ? (session ? `in:${session.email}` : "guest") : "loading"}</p>;
}

function tree(post: PostFn<unknown>, extra: Partial<React.ComponentProps<typeof SaveButton>> = {}) {
  return (
    <AuthProvider>
      <Who />
      <SaveButton
        setup={SETUP}
        result={RESULT}
        stale={false}
        loading={false}
        post={post}
        {...extra}
      />
    </AuthProvider>
  );
}

function mount(post: PostFn<unknown>) {
  return render(tree(post));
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
    await screen.findByText("in:a@example.test");
    fireEvent.click(screen.getByRole("button", { name: "Save prediction" }));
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
    await screen.findByText("in:a@example.test");
    fireEvent.click(screen.getByRole("button", { name: "Save prediction" }));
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
    view.rerender(tree(post, { setup: { ...SETUP, toss_decision: "field" } }));
    expect(
      await screen.findByRole("button", { name: "Save prediction" }),
    ).toBeInTheDocument();
  });

  it.each([
    ["no result", { result: undefined }],
    ["a stale result", { stale: true }],
    ["a result for an older setup (not settled yet)", { loading: true }],
  ])("is disabled with %s and never posts", async (_name, extra) => {
    vi.mocked(getSupabase).mockReturnValue(
      fakeSupabase({ email: "a@example.test" }).client as never,
    );
    const post = vi.fn();
    render(tree(post, extra));
    await screen.findByText("in:a@example.test");
    const btn = screen.getByRole("button", { name: "Save prediction" });
    expect(btn).toBeDisabled();
    fireEvent.click(btn);
    expect(post).not.toHaveBeenCalled();
  });
});
