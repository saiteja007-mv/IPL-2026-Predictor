import { act, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { GroundSlot } from "./GroundSlot";
import { resetGroundSupportCache } from "./useGroundMode";
import type { VenueData } from "./venueData";

vi.mock("next/dynamic", () => ({
  default: () =>
    function Ground3DStub() {
      return <div data-testid="g3d" />;
    },
}));

const V = (n: number): VenueData => ({ prof: { field: [n, n], outer: [n + 40, n + 40] } });
const WANK = V(60);
const CHEP = V(62);

function slot(venueKey: string, venue: VenueData | null) {
  return (
    <GroundSlot
      venueKey={venueKey}
      venue={venue}
      fieldingXI={[]}
      ballT={0.5}
      fallback={<div data-testid="g2d" />}
    />
  );
}

describe("GroundSlot", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockImplementation((() => ({})) as never);
    Object.defineProperty(window, "matchMedia", {
      configurable: true,
      writable: true,
      value: (q: string) => ({ matches: false, media: q, addEventListener() {}, removeEventListener() {} }),
    });
    window.localStorage.clear();
    resetGroundSupportCache();
  });
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    resetGroundSupportCache();
  });

  test("a revisit to a venue that once timed out keeps the 3D view while it loads", () => {
    const { rerender } = render(slot("wankhede", WANK));
    expect(screen.getByTestId("g3d")).toBeInTheDocument();

    // chepauk never loads: after the grace period it drops to 2D
    rerender(slot("chepauk", null));
    expect(screen.getByTestId("g3d")).toBeInTheDocument();
    act(() => void vi.advanceTimersByTime(3100));
    expect(screen.getByTestId("g2d")).toBeInTheDocument();

    rerender(slot("wankhede", WANK));
    expect(screen.getByTestId("g3d")).toBeInTheDocument();

    // back to chepauk while it loads again: no flash of 2D
    rerender(slot("chepauk", null));
    expect(screen.getByTestId("g3d")).toBeInTheDocument();
    expect(screen.queryByTestId("g2d")).toBeNull();

    rerender(slot("chepauk", CHEP));
    expect(screen.getByTestId("g3d")).toBeInTheDocument();
  });
});
