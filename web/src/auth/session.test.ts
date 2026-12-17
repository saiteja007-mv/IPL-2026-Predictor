import { beforeEach, describe, expect, it, vi } from "vitest";
import { createElement, type ReactNode } from "react";
import { act, renderHook, screen, waitFor } from "@testing-library/react";
import { ApiError } from "@/lib/api";
import { getSupabase } from "@/lib/supabase";
import { AuthProvider } from "./AuthProvider";
import { fakeSupabase } from "./fakeSupabase";
import { useSession } from "./useSession";

vi.mock("@/lib/supabase", () => {
  const getSupabase = vi.fn();
  return { getSupabase, isSupabaseConfigured: () => getSupabase() !== null };
});

const wrapper = ({ children }: { children: ReactNode }) =>
  createElement(AuthProvider, null, children);

beforeEach(() => vi.mocked(getSupabase).mockReset());

describe("useSession", () => {
  it("on401 sign_in_required opens sign-in without signing out", async () => {
    const fake = fakeSupabase({ email: "a@example.test" });
    vi.mocked(getSupabase).mockReturnValue(fake.client as never);
    const { result } = renderHook(() => useSession(), { wrapper });
    await waitFor(() => expect(result.current.session).not.toBeNull());
    act(() => result.current.on401("sign_in_required"));
    expect(await screen.findByRole("dialog")).toHaveTextContent(
      "Sign in to save predictions.",
    );
    expect(fake.auth.signOut).not.toHaveBeenCalled();
  });

  it("502 and 503 give a plain message and never sign out", async () => {
    const fake = fakeSupabase({ email: "a@example.test" });
    vi.mocked(getSupabase).mockReturnValue(fake.client as never);
    const { result } = renderHook(() => useSession(), { wrapper });
    await waitFor(() => expect(result.current.session).not.toBeNull());
    for (const [status, detail] of [
      [502, "history_unavailable"],
      [503, "history_not_configured"],
    ] as const) {
      expect(result.current.describeError(new ApiError(status, detail))).toBe(
        "History is unavailable right now. Try again later.",
      );
    }
    expect(fake.auth.signOut).not.toHaveBeenCalled();
    expect(result.current.session).not.toBeNull();
  });

  it("without Supabase config the dialog says sign-in is not set up", async () => {
    vi.mocked(getSupabase).mockReturnValue(null);
    const { result } = renderHook(() => useSession(), { wrapper });
    act(() => result.current.openSignIn());
    expect(await screen.findByRole("dialog")).toHaveTextContent(
      "Sign-in is not set up yet.",
    );
  });

  describe("signUp", () => {
    async function setup() {
      const fake = fakeSupabase(null);
      vi.mocked(getSupabase).mockReturnValue(fake.client as never);
      const { result } = renderHook(() => useSession(), { wrapper });
      await waitFor(() => expect(result.current.ready).toBe(true));
      return { fake, result };
    }

    it("sends the display name and upserts the profile when a session comes back", async () => {
      const { fake, result } = await setup();
      fake.auth.signUp.mockResolvedValueOnce({
        data: { session: { access_token: "t" }, user: { id: "u9" } },
        error: null,
      });
      let res: Awaited<ReturnType<typeof result.current.signUp>> | undefined;
      await act(async () => {
        res = await result.current.signUp("a@example.test", "secret1", "Asha");
      });
      expect(res).toEqual({ ok: true });
      expect(fake.auth.signUp).toHaveBeenCalledWith({
        email: "a@example.test",
        password: "secret1",
        options: { data: { display_name: "Asha" } },
      });
      expect(fake.client.from).toHaveBeenCalledWith("user_profiles");
      expect(fake.upsert).toHaveBeenCalledWith({ id: "u9", display_name: "Asha" });
    });

    it("asks to confirm by email when no session comes back", async () => {
      const { fake, result } = await setup();
      let res: Awaited<ReturnType<typeof result.current.signUp>> | undefined;
      await act(async () => {
        res = await result.current.signUp("a@example.test", "secret1", "Asha");
      });
      expect(res).toEqual({
        ok: true,
        message: "Account created. Check your email to confirm, then sign in.",
      });
      expect(fake.upsert).not.toHaveBeenCalled();
    });

    it("refuses a password under 6 characters without calling Supabase", async () => {
      const { fake, result } = await setup();
      let res: Awaited<ReturnType<typeof result.current.signUp>> | undefined;
      await act(async () => {
        res = await result.current.signUp("a@example.test", "12345", "Asha");
      });
      expect(res).toEqual({
        ok: false,
        message: "Password must be at least 6 characters.",
      });
      expect(fake.auth.signUp).not.toHaveBeenCalled();
    });
  });

  it("a rejected getSession still becomes ready, as a guest", async () => {
    const fake = fakeSupabase(null);
    fake.auth.getSession.mockRejectedValueOnce(new Error("storage unreadable"));
    vi.mocked(getSupabase).mockReturnValue(fake.client as never);
    const { result } = renderHook(() => useSession(), { wrapper });
    await waitFor(() => expect(result.current.ready).toBe(true));
    expect(result.current.session).toBeNull();
  });
});
