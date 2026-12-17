export type Vec3 = [number, number, number];

export type Flight = {
  from: Vec3;
  to: Vec3;
  /** Where the camera looks at the start and the end; it turns between the two. */
  lookFrom: Vec3;
  lookTo: Vec3;
  /** Metres climbed at the midpoint: high between venues, 0 for a swoop down to a fielder. */
  arc: number;
  startS: number;
  durationS: number;
  swapped: boolean;
};

export type FlightStep = { pos: Vec3; look: Vec3; done: boolean; swapNow: boolean };

export type FlightOpts = { lookFrom?: Vec3; lookTo?: Vec3; arc?: number };

const ORIGIN: Vec3 = [0, 0, 0];
const lerp3 = (a: Vec3, b: Vec3, e: number): Vec3 => [
  a[0] + (b[0] - a[0]) * e,
  a[1] + (b[1] - a[1]) * e,
  a[2] + (b[2] - a[2]) * e,
];

/** How high the camera climbs at the midpoint of a flight, in metres. */
export const ARC_PEAK = 380;

export const ease = (t: number) =>
  t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;

export function startFlight(
  from: Vec3,
  to: Vec3,
  nowS: number,
  durationS = 1.8,
  opts: FlightOpts = {},
): Flight {
  return {
    from: [...from],
    to: [...to],
    lookFrom: [...(opts.lookFrom ?? ORIGIN)],
    lookTo: [...(opts.lookTo ?? ORIGIN)],
    arc: opts.arc ?? ARC_PEAK,
    startS: nowS,
    durationS,
    swapped: false,
  };
}

/**
 * Wall-clock position along a flight. `swapNow` is true once, on the first
 * step past the midpoint (it flips `f.swapped`), so a slow frame rate never
 * stretches the flight or fires the venue swap twice.
 */
export function stepFlight(f: Flight, nowS: number): FlightStep {
  const raw = (nowS - f.startS) / f.durationS;
  const done = raw >= 1 - 1e-9; // tolerate float error in (start + duration) - start
  const t = done ? 1 : Math.max(0, raw);
  const e = ease(t);
  const pos: Vec3 = done ? [...f.to] : lerp3(f.from, f.to, e);
  if (!done) pos[1] += Math.sin(Math.PI * e) * f.arc;
  const look: Vec3 = done ? [...f.lookTo] : lerp3(f.lookFrom, f.lookTo, e);
  const swapNow = !f.swapped && t > 0.5;
  if (swapNow) f.swapped = true;
  return { pos, look, done, swapNow };
}

/** Aim a flight at a new target, starting from where the camera is (and looks) now. */
export function retarget(
  f: Flight,
  to: Vec3,
  nowS: number,
  opts: Omit<FlightOpts, "lookFrom"> = {},
  durationS = f.durationS,
): Flight {
  const { pos, look } = stepFlight({ ...f }, nowS);
  return startFlight(pos, to, nowS, durationS, { ...opts, lookFrom: look });
}

type Dest = { venue: unknown; style: unknown };

/**
 * Should a venue prop trigger a new flight? Compare with where the camera is
 * headed (`pending`), not the scene on screen, so flying A to B and asking for
 * A again retargets, while a repeated effect run for B does not restart the clock.
 */
export function needsLaunch(
  rig: { shown: Dest; pending: Dest | null },
  venue: unknown,
  style: unknown,
): boolean {
  const dest = rig.pending ?? rig.shown;
  return venue !== dest.venue || style !== dest.style;
}
