import { describe, expect, test } from "vitest";
import { needsLaunch, retarget, startFlight, stepFlight, type Vec3 } from "./flight";

const A: Vec3 = [0, 100, 300];
const B: Vec3 = [90, 400, 700];
const C: Vec3 = [-50, 200, 500];

/** Step a flight at a fixed frame rate up to `untilS`, then once exactly at `untilS`. */
function stepAt(f: ReturnType<typeof startFlight>, fps: number, untilS: number) {
  let last = stepFlight(f, 0);
  for (let t = 1 / fps; t < untilS; t += 1 / fps) last = stepFlight(f, t);
  return stepFlight(f, untilS) ?? last;
}

describe("flight", () => {
  test("flight finishes at 1.8 s whatever the frame rate", () => {
    for (const fps of [6, 60]) {
      const f = startFlight(A, B, 0);
      const end = stepAt(f, fps, 1.8);
      expect(end.done).toBe(true);
      expect(end.pos).toEqual(B);
    }
  });

  test("flight is not done before 1.8 s", () => {
    const f = startFlight(A, B, 10);
    expect(stepFlight(f, 10.9).done).toBe(false);
    expect(stepFlight(f, 11.79).done).toBe(false);
    expect(stepFlight(f, 11.8).done).toBe(true);
  });

  test("the arc peaks near +380 at the midpoint", () => {
    const f = startFlight([0, 0, 0], [0, 0, 0], 0);
    expect(stepFlight(f, 0.9).pos[1]).toBeCloseTo(380, 5);
    expect(stepFlight(f, 0).pos).toEqual([0, 0, 0]);
  });

  test("swapNow fires exactly once after the midpoint", () => {
    const f = startFlight(A, B, 0);
    const swaps: number[] = [];
    const times: number[] = [];
    for (let t = 0; t <= 2.0; t += 1 / 30) times.push(t);
    times.forEach((t, i) => {
      if (stepFlight(f, t).swapNow) swaps.push(i);
    });
    expect(swaps).toHaveLength(1);
    const firstPast = times.findIndex((t) => t / 1.8 > 0.5);
    expect(swaps[0]).toBe(firstPast);
  });

  test("retarget mid-flight continues from the current position", () => {
    const f = startFlight(A, B, 0);
    const mid = stepFlight(f, 0.6).pos;
    const g = retarget(f, C, 0.6);
    expect(g.from).toEqual(mid);
    expect(g.to).toEqual(C);
    expect(stepFlight(g, 0.6).pos).toEqual(mid);
    expect(stepFlight(g, 0.6 + 1.79).done).toBe(false);
    const end = stepFlight(g, 0.6 + 1.8);
    expect(end.done).toBe(true);
    expect(end.pos).toEqual(C);
  });

  test("a retargeted flight swaps again at its own midpoint", () => {
    const f = startFlight(A, B, 0);
    stepFlight(f, 0.95); // first flight has swapped
    const g = retarget(f, C, 1.0);
    expect(g.swapped).toBe(false);
    expect(stepFlight(g, 1.1).swapNow).toBe(false);
    expect(stepFlight(g, 1.0 + 0.95).swapNow).toBe(true);
    expect(stepFlight(g, 1.0 + 1.0).swapNow).toBe(false);
  });
});

describe("needsLaunch", () => {
  const A = { venue: { n: "a" }, style: { k: "a" } };
  const B = { venue: { n: "b" }, style: { k: "b" } };

  test("idle: only a different venue launches", () => {
    const rig = { shown: A, pending: null };
    expect(needsLaunch(rig, A.venue, A.style)).toBe(false);
    expect(needsLaunch(rig, B.venue, B.style)).toBe(true);
  });

  test("flying A to B: a repeat for B does not restart, going back to A does", () => {
    const rig = { shown: A, pending: B };
    expect(needsLaunch(rig, B.venue, B.style)).toBe(false);
    expect(needsLaunch(rig, A.venue, A.style)).toBe(true);
  });

  test("the camera turns from one look target to the other", () => {
    const f = startFlight([0, 9, 0], [9, 9, 9], 0, 1, { lookFrom: [0, 0, 0], lookTo: [10, 2, 4], arc: 0 });
    expect(stepFlight(f, 0).look).toEqual([0, 0, 0]);
    expect(stepFlight(f, 0.5).look).toEqual([5, 1, 2]);
    expect(stepFlight(f, 1).look).toEqual([10, 2, 4]);
  });

  test("an arc of 0 swoops straight, with no climb", () => {
    const f = startFlight([0, 100, 0], [0, 0, 0], 0, 1, { arc: 0 });
    expect(stepFlight(f, 0.5).pos[1]).toBeCloseTo(50);
  });

  test("retarget keeps the current look as the new start", () => {
    const f = startFlight([0, 9, 0], [9, 9, 9], 0, 1, { lookTo: [10, 0, 0], arc: 0 });
    const g = retarget(f, [5, 5, 5], 0.5, { lookTo: [0, 0, 0] });
    expect(g.lookFrom).toEqual([5, 0, 0]);
    expect(g.arc).toBe(380);
  });
});
