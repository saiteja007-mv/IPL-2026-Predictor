import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, apiDelete, apiDownload, apiGet, apiPost } from "./api";

function mockFetch(status: number, body: unknown, statusText = "") {
  const fn = vi.fn().mockImplementation(() =>
    Promise.resolve(
      new Response(JSON.stringify(body), {
        status,
        statusText,
        headers: { "Content-Type": "application/json" },
      }),
    ),
  );
  vi.stubGlobal("fetch", fn);
  return fn;
}

afterEach(() => vi.unstubAllGlobals());

describe("api client", () => {
  it("throws ApiError with status and detail on 422", async () => {
    mockFetch(422, { detail: "team1 and team2 must differ" });
    const err: unknown = await apiPost("/predict", {}).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ApiError);
    if (!(err instanceof ApiError)) throw new Error("expected ApiError");
    expect(err.status).toBe(422);
    expect(err.detail).toBe("team1 and team2 must differ");
  });

  it("throws ApiError on 401 and falls back to status text", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response("nope", { status: 401, statusText: "Unauthorized" }),
      ),
    );
    const err: unknown = await apiGet("/me").catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ApiError);
    if (!(err instanceof ApiError)) throw new Error("expected ApiError");
    expect(err.status).toBe(401);
    expect(err.detail).toBe("Unauthorized");
  });

  it("sends the bearer token only when given", async () => {
    const fn = mockFetch(200, { ok: true });
    await apiPost("/x", { a: 1 }, { token: "abc" });
    await apiPost("/x", { a: 1 });
    const first = (fn.mock.calls[0][1] as RequestInit).headers as Headers;
    const second = (fn.mock.calls[1][1] as RequestInit).headers as Headers;
    expect(first.get("Authorization")).toBe("Bearer abc");
    expect(second.get("Authorization")).toBeNull();
  });

  it("apiGet and apiDelete send the token; apiDelete accepts 204", async () => {
    const fn = vi.fn().mockResolvedValue(new Response(null, { status: 204 }));
    vi.stubGlobal("fetch", fn);
    await apiDelete("/history/1", { token: "abc" });
    await apiGet("/history", { token: "abc" });
    const init = fn.mock.calls[0][1] as RequestInit;
    expect(init.method).toBe("DELETE");
    expect((init.headers as Headers).get("Authorization")).toBe("Bearer abc");
    expect(((fn.mock.calls[1][1] as RequestInit).headers as Headers).get("Authorization")).toBe("Bearer abc");
  });

  it("apiDownload returns a blob and throws ApiError on 401", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response("xlsx-bytes", { status: 200 })));
    expect(await (await apiDownload("/history/export.xlsx", { token: "t" })).text()).toBe("xlsx-bytes");
    mockFetch(401, { detail: "session_expired" });
    const err: unknown = await apiDownload("/x", { token: "t" }).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect((err as ApiError).detail).toBe("session_expired");
  });
});
