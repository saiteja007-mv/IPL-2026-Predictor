import { beforeEach, describe, expect, it, vi } from "vitest";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { AuthProvider } from "@/auth/AuthProvider";
import { fakeSupabase } from "@/auth/fakeSupabase";
import * as api from "@/lib/api";
import { ApiError } from "@/lib/api";
import { getSupabase } from "@/lib/supabase";
import HistoryPage from "./page";

vi.mock("@/lib/supabase", () => {
  const getSupabase = vi.fn();
  return { getSupabase, isSupabaseConfigured: () => getSupabase() !== null };
});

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

  it("exports with the token, names the file and revokes the blob URL", async () => {
    vi.mocked(getSupabase).mockReturnValue(
      fakeSupabase({ email: "a@example.test" }).client as never,
    );
    vi.spyOn(api, "apiGet").mockResolvedValue(ROWS);
    const dl = vi.spyOn(api, "apiDownload").mockResolvedValue(new Blob(["x"]));
    const create = vi.fn(() => "blob:test");
    const revoke = vi.fn();
    vi.stubGlobal("URL", Object.assign(URL, { createObjectURL: create, revokeObjectURL: revoke }));
    const names: string[] = [];
    vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(function (this: HTMLAnchorElement) {
      names.push(this.download);
    });
    mount();
    await screen.findByText("Not played yet");
    fireEvent.click(screen.getByRole("button", { name: "Export to Excel" }));
    await waitFor(() => expect(revoke).toHaveBeenCalledWith("blob:test"));
    expect(dl).toHaveBeenCalledWith("/history/export.xlsx", { token: "tok" });
    expect(names).toEqual(["ipl-predictions.xlsx"]);
  });

  it("revokes the blob URL after the click, not during it, and ignores a double click", async () => {
    vi.mocked(getSupabase).mockReturnValue(
      fakeSupabase({ email: "a@example.test" }).client as never,
    );
    vi.spyOn(api, "apiGet").mockResolvedValue(ROWS);
    const dl = vi.spyOn(api, "apiDownload").mockResolvedValue(new Blob(["x"]));
    const revoke = vi.fn();
    vi.stubGlobal(
      "URL",
      Object.assign(URL, { createObjectURL: () => "blob:test", revokeObjectURL: revoke }),
    );
    const revokedAtClick: number[] = [];
    vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {
      revokedAtClick.push(revoke.mock.calls.length);
    });
    mount();
    await screen.findByText("Not played yet");
    const btn = screen.getByRole("button", { name: "Export to Excel" });
    fireEvent.click(btn);
    fireEvent.click(btn);
    await waitFor(() => expect(revoke).toHaveBeenCalledWith("blob:test"));
    expect(dl).toHaveBeenCalledTimes(1);
    expect(revokedAtClick).toEqual([0]); // nothing revoked when the link was clicked
    expect(revoke).toHaveBeenCalledTimes(1);
    await waitFor(() => expect(btn).toBeEnabled());
  });

  it("an expired session signs out and opens sign-in", async () => {
    const fake = fakeSupabase({ email: "a@example.test" });
    vi.mocked(getSupabase).mockReturnValue(fake.client as never);
    vi.spyOn(api, "apiGet").mockRejectedValue(new ApiError(401, "session_expired"));
    mount();
    expect(await screen.findByRole("dialog")).toHaveTextContent(
      "Your session expired. Sign in again.",
    );
    expect(fake.auth.signOut).toHaveBeenCalled();
  });

  it("502 shows the plain message and stays signed in", async () => {
    const fake = fakeSupabase({ email: "a@example.test" });
    vi.mocked(getSupabase).mockReturnValue(fake.client as never);
    vi.spyOn(api, "apiGet").mockRejectedValue(new ApiError(502, "history_unavailable"));
    mount();
    expect(
      await screen.findByText("History is unavailable right now. Try again later."),
    ).toBeInTheDocument();
    expect(fake.auth.signOut).not.toHaveBeenCalled();
    expect(screen.getByRole("button", { name: "Export to Excel" })).toBeInTheDocument();
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("drops the previous user's rows after sign-out", async () => {
    const fake = fakeSupabase({ email: "a@example.test" });
    vi.mocked(getSupabase).mockReturnValue(fake.client as never);
    vi.spyOn(api, "apiGet").mockResolvedValue(ROWS);
    mount();
    await screen.findByText("Called it");
    await act(async () => {
      await fake.auth.signOut();
    });
    expect(screen.queryByText("Called it")).toBeNull();
    expect(screen.getByText("Sign in to see your saved predictions.")).toBeInTheDocument();
  });
});
