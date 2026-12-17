import { act, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { resetGroundSupportCache, useGroundMode } from "./useGroundMode";
import type { VenueData } from "./venueData";

const VENUE: VenueData = { prof: { field: [60, 60], outer: [100, 100] } };

function env(opts: { webgl?: boolean; reduce?: boolean; off?: boolean }) {
  const { webgl = true, reduce = false, off = false } = opts;
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockImplementation(
    (() => (webgl ? {} : null)) as never,
  );
  Object.defineProperty(window, "matchMedia", {
    configurable: true,
    writable: true,
    value: (q: string) => ({
      matches: reduce && q.includes("prefers-reduced-motion"),
      media: q,
      addEventListener: () => {},
      removeEventListener: () => {},
    }),
  });
  window.localStorage.clear();
  if (off) window.localStorage.setItem("ground3d", "off");
  resetGroundSupportCache();
}

describe("useGroundMode", () => {
  beforeEach(() => vi.restoreAllMocks());
  afterEach(() => {
    window.localStorage.clear();
    resetGroundSupportCache();
  });

  test("is 3d when WebGL works, motion is allowed and the switch is not off", () => {
    env({});
    expect(renderHook(() => useGroundMode(VENUE)).result.current).toBe("3d");
  });

  test("ground mode is 2d under reduced motion, without WebGL, or when switched off", () => {
    env({ reduce: true });
    expect(renderHook(() => useGroundMode(VENUE)).result.current).toBe("2d");
    env({ webgl: false });
    expect(renderHook(() => useGroundMode(VENUE)).result.current).toBe("2d");
    env({ off: true });
    expect(renderHook(() => useGroundMode(VENUE)).result.current).toBe("2d");
  });

  test("is 2d without venue data", () => {
    env({});
    expect(renderHook(() => useGroundMode(null)).result.current).toBe("2d");
  });

  test("follows the toggle without a reload", () => {
    env({});
    const { result } = renderHook(() => useGroundMode(VENUE));
    expect(result.current).toBe("3d");
    act(() => {
      window.localStorage.setItem("ground3d", "off");
      window.dispatchEvent(new Event("ground3d-change"));
    });
    expect(result.current).toBe("2d");
  });
});
