import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { loadMatchData } from "./initialData";

const cacheLife = vi.hoisted(() => vi.fn());
vi.mock("next/cache", () => ({ cacheLife }));

describe("loadMatchData", () => {
  beforeEach(() => {
    process.env.NEXT_PUBLIC_API_URL = "http://api.test/";
  });
  afterEach(() => {
    cacheLife.mockClear();
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
    delete process.env.NEXT_PUBLIC_API_URL;
  });

  it("returns squads and venues", async () => {
    const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
      void init;
      return Response.json(url.endsWith("/squads") ? { teams: {} } : []);
    });
    vi.stubGlobal("fetch", fetchMock);
    expect(await loadMatchData()).toEqual({ squads: { teams: {} }, venues: [] });
    expect(fetchMock.mock.calls[0][0]).toBe("http://api.test/squads");
    expect(fetchMock.mock.calls[0][1]?.signal).toBeInstanceOf(AbortSignal);
  });

  it("warns and returns null on a timeout or error", async () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    vi.stubGlobal("fetch", vi.fn(async () => { throw new DOMException("timed out", "TimeoutError"); }));
    expect(await loadMatchData()).toBeNull();
    expect(warn).toHaveBeenCalled();
  });

  it("does not remember a failure: once the API is back the next call returns data", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => {});
    let up = false;
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        if (!up) throw new TypeError("fetch failed");
        return Response.json(url.endsWith("/squads") ? { teams: {} } : []);
      }),
    );
    expect(await loadMatchData()).toBeNull();
    // the data-less page may only be cached briefly, not for the data's hour
    expect(cacheLife).toHaveBeenLastCalledWith(expect.objectContaining({ expire: 300 }));
    up = true;
    expect(await loadMatchData()).toEqual({ squads: { teams: {} }, venues: [] });
  });

  it("returns null without fetching when no API is configured", async () => {
    delete process.env.NEXT_PUBLIC_API_URL;
    const fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);
    expect(await loadMatchData()).toBeNull();
    expect(fetchMock).not.toHaveBeenCalled();
  });
});
