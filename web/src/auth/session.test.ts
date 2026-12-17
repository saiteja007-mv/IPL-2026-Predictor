import { beforeEach, describe, expect, it, vi } from "vitest";
import { createElement, type ReactNode } from "react";
import { act, renderHook, screen, waitFor } from "@testing-library/react";
import { ApiError } from "@/lib/api";
import { getSupabase } from "@/lib/supabase";
import { AuthProvider } from "./AuthProvider";
import { fakeSupabase } from "./fakeSupabase";
import { useSession } from "./useSession";

vi.mock("@/lib/supabase", () => ({ getSupabase: vi.fn() }));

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
});
