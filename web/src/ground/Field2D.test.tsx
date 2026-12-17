import { render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { Field2D } from "./Field2D";
import { FIELD_SPOTS, XI_POS } from "./fieldSpots";
import { loadVenue, type VenueData } from "./venueData";

const SAMPLE_FIELD = Array.from({ length: 180 }, (_, i) =>
  72 + 6 * Math.cos((i * 2 * Math.PI) / 180),
);
const SAMPLE_OUTER = Array.from({ length: 180 }, () => 105);
const SAMPLE_VENUE: VenueData = {
  prof: { field: SAMPLE_FIELD, outer: SAMPLE_OUTER },
};

const SAMPLE_FIELDERS = [
  "Ryan Rickelton",
  "Rohit Sharma",
  "Jasprit Bumrah",
  "Mitchell Santner",
  "Suryakumar Yadav",
  "Tilak Varma",
  "Will Jacks",
  "Naman Dhir",
  "Hardik Pandya",
  "Deepak Chahar",
  "Trent Boult",
];

afterEach(() => {
  vi.restoreAllMocks();
});

describe("FIELD_SPOTS", () => {
  it("has 11 normalised fielder coordinates matching XI_POS labels", () => {
    expect(FIELD_SPOTS).toHaveLength(11);
    expect(XI_POS).toHaveLength(11);
    expect(XI_POS[0]).toBe("keeping");
    expect(XI_POS[10]).toBe("third man");
    for (const [fx, fz] of FIELD_SPOTS) {
      expect(Math.abs(fx)).toBeLessThanOrEqual(1);
      expect(Math.abs(fz)).toBeLessThanOrEqual(1);
    }
  });
});

describe("Field2D", () => {
  it("Field2D shows the OSM credit and a generic oval when venue is null", () => {
    const { container } = render(
      <Field2D venue={null} fielders={SAMPLE_FIELDERS} ballT={0.5} />,
    );

    expect(
      screen.getByText(/©\s*OpenStreetMap contributors/i),
    ).toBeInTheDocument();
    expect(
      container.querySelector("ellipse[data-shape='generic']"),
    ).not.toBeNull();
    expect(container.querySelectorAll("[data-fielder]")).toHaveLength(11);
  });

  it("draws the venue outfield polygon from prof.field when venue is loaded", () => {
    const { container } = render(
      <Field2D venue={SAMPLE_VENUE} fielders={SAMPLE_FIELDERS} ballT={0.25} />,
    );

    expect(
      container.querySelector("path[data-shape='venue']"),
    ).not.toBeNull();
    expect(
      container.querySelector("ellipse[data-shape='generic']"),
    ).toBeNull();
    expect(
      screen.getByText(/©\s*OpenStreetMap contributors/i),
    ).toBeInTheDocument();
  });

  it("positions the ball closer to team1 end (top) when ballT is low and team2 end (bottom) when ballT is high", () => {
    const { container, rerender } = render(
      <Field2D venue={null} fielders={SAMPLE_FIELDERS} ballT={0} />,
    );
    const ballTop = container.querySelector("[data-testid='field-ball']");
    const y0 = Number(ballTop?.getAttribute("data-ball-y"));

    rerender(<Field2D venue={null} fielders={SAMPLE_FIELDERS} ballT={1} />);
    const ballBottom = container.querySelector("[data-testid='field-ball']");
    const y1 = Number(ballBottom?.getAttribute("data-ball-y"));

    expect(y0).toBeLessThan(0);
    expect(y1).toBeGreaterThan(0);
  });
});

describe("loadVenue", () => {
  it("returns null without fetching when has_3d is false", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch");
    const data = await loadVenue({
      key: "neutral",
      has_3d: false,
      data_url: "/venues/neutral.json",
    });
    expect(data).toBeNull();
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  it("returns null when fetch fails or responds non-ok", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(null, { status: 404 }),
    );
    const data = await loadVenue("missing");
    expect(data).toBeNull();
  });

  it("loads VenueData from /venues/<key>.json when available", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(JSON.stringify(SAMPLE_VENUE), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );
    const data = await loadVenue("wankhede");
    expect(data).toEqual(SAMPLE_VENUE);
  });
});
