import { beforeEach, describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { AuthProvider } from "@/auth/AuthProvider";
import { fakeSupabase } from "@/auth/fakeSupabase";
import * as api from "@/lib/api";
import { getSupabase } from "@/lib/supabase";
import HistoryPage from "./page";

vi.mock("@/lib/supabase", () => ({ getSupabase: vi.fn() }));

const ROW = {
  team1: "MI",
  team2: "CSK",
  venue: "Wankhede Stadium",
  t1_prob: 0.62,
  t2_prob: 0.38,
  predicted_winner: "MI",
};
const ROWS = [
  { id: 1, ...ROW, outcome: null },
  { id: 2, ...ROW, outcome: { winner: "MI", correct: true } },
  { id: 3, ...ROW, outcome: { winner: "CSK", correct: false } },
];

function mount() {
  return render(
    <AuthProvider>
      <HistoryPage />
    </AuthProvider>,
  );
}

beforeEach(() => {
  vi.mocked(getSupabase).mockReset();
  vi.restoreAllMocks();
});

describe("History page", () => {
  it("shows a sign-in prompt to a guest, not an error", async () => {
    vi.mocked(getSupabase).mockReturnValue(fakeSupabase(null).client as never);
    mount();
    expect(await screen.findByText("Sign in to see your saved predictions.")).toBeInTheDocument();
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("lists outcomes as text and deletes only after confirmation", async () => {
    vi.mocked(getSupabase).mockReturnValue(
      fakeSupabase({ email: "a@example.test" }).client as never,
    );
    vi.spyOn(api, "apiGet").mockResolvedValue(ROWS);
    const del = vi.spyOn(api, "apiDelete").mockResolvedValue(undefined);
    mount();
    expect(await screen.findByText("Not played yet")).toBeInTheDocument();
    expect(screen.getByText("Called it")).toBeInTheDocument();
    expect(screen.getByText("Missed")).toBeInTheDocument();

    fireEvent.click(screen.getAllByRole("button", { name: /^Delete MI vs CSK/ })[0]);
    expect(del).not.toHaveBeenCalled();
    fireEvent.click(await screen.findByRole("button", { name: "Delete" }));
    await waitFor(() => expect(del).toHaveBeenCalledWith("/history/1", { token: "tok" }));
    await waitFor(() => expect(screen.queryByText("Not played yet")).toBeNull());
  });
});
