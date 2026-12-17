import { describe, expect, it } from "vitest";
import { TEAMS } from "./teams";
import { BAR_OUTLINE, BAR_TRACK } from "./WhyBars";

function channel(v: number): number {
  const c = v / 255;
  return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
}

function luminance(hex: string): number {
  const n = parseInt(hex.slice(1), 16);
  return (
    0.2126 * channel((n >> 16) & 255) +
    0.7152 * channel((n >> 8) & 255) +
    0.0722 * channel(n & 255)
  );
}

export function contrast(a: string, b: string): number {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return (hi + 0.05) / (lo + 0.05);
}

describe("teams", () => {
  it("has the 10 IPL teams", () => {
    expect(TEAMS.map((t) => t.code).sort()).toEqual(
      ["CSK", "DC", "GT", "KKR", "LSG", "MI", "PK", "RCB", "RR", "SRH"],
    );
  });

  it.each(TEAMS)("$code text has WCAG contrast >= 4.5 on primary", (t) => {
    expect(contrast(t.text, t.primary)).toBeGreaterThanOrEqual(4.5);
  });

  // WCAG 1.4.11: a bar must reach 3:1 against what it sits on. Fill or outline may carry it.
  it.each(TEAMS)("$code why-bar stands out from its track at >= 3:1", (t) => {
    expect(
      Math.max(contrast(t.primary, BAR_TRACK), contrast(BAR_OUTLINE, BAR_TRACK)),
    ).toBeGreaterThanOrEqual(3);
  });

  it("the dark team colours need the outline (their fill alone fails 3:1)", () => {
    for (const code of ["GT", "KKR"]) {
      const t = TEAMS.find((x) => x.code === code)!;
      expect(contrast(t.primary, BAR_TRACK)).toBeLessThan(3);
    }
    expect(contrast(BAR_OUTLINE, BAR_TRACK)).toBeGreaterThanOrEqual(3);
  });
});
