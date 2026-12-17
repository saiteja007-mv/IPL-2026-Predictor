import { describe, expect, it } from "vitest";
import { TEAMS } from "./teams";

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
});
