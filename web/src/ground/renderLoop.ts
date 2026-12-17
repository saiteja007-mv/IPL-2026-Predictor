// Helpers for the 3D scene's render-on-demand loop (kept apart from three.js so they are testable).

/** Longest step the ball roll may take: after an idle spell the clock's delta is huge. */
export const MAX_FRAME_DT = 1 / 30;

export const frameDt = (dt: number) => Math.min(Math.max(dt, 0), MAX_FRAME_DT);

/** The ball is close enough to its mark that no more frames are needed. */
export const ballSettled = (z: number, targetZ: number) => Math.abs(targetZ - z) < 0.01;

/**
 * Calls `onChange` with whether `el` is on screen. Without IntersectionObserver
 * (old browsers, jsdom) the element counts as visible and `onChange` never fires.
 */
export function watchVisibility(el: Element, onChange: (visible: boolean) => void): () => void {
  if (typeof IntersectionObserver === "undefined") return () => {};
  const io = new IntersectionObserver((entries) => {
    const last = entries[entries.length - 1];
    if (last) onChange(last.isIntersecting);
  });
  io.observe(el);
  return () => io.disconnect();
}
