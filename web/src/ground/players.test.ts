import { describe, expect, test } from "vitest";
import { fielderView, PLAYER_SCALE } from "./players";

const dist = (a: number[], b: number[]) => Math.hypot(a[0] - b[0], a[2] - b[2]);

describe("fielderView", () => {
  test.each([
    ["deep fielder", 40, -30],
    ["keeper behind the striker", 0, 30],
    ["bowler", 0, -30],
  ])("sits behind the %s at head height, looking at the pitch", (_, x, z) => {
    const { pos, look } = fielderView(x, z);
    expect(dist(pos, look)).toBeGreaterThan(dist([x, 0, z], look)); // behind him
    expect(dist(pos, [x, 0, z])).toBeLessThan(PLAYER_SCALE * 3); // close to him
    expect(pos[1]).toBeGreaterThan(PLAYER_SCALE * 1.8); // above his head
    expect(Math.abs(look[0])).toBeLessThan(2); // aimed at the pitch
  });
});
