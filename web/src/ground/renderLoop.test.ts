import { afterEach, describe, expect, it, vi } from "vitest";
import { MAX_FRAME_DT, ballSettled, frameDt, watchVisibility } from "./renderLoop";

afterEach(() => vi.unstubAllGlobals());

describe("renderLoop", () => {
  it("caps the frame step so a long idle never snaps the ball to its mark", () => {
    expect(frameDt(30)).toBe(MAX_FRAME_DT);
    expect(frameDt(0.01)).toBe(0.01);
    expect(frameDt(-1)).toBe(0);
  });

  it("settles when the ball is within a centimetre of its mark", () => {
    expect(ballSettled(1.005, 1)).toBe(true);
    expect(ballSettled(1.5, 1)).toBe(false);
  });

  it("reports on-screen and off-screen changes, and stops on cleanup", () => {
    let cb: IntersectionObserverCallback = () => {};
    const disconnect = vi.fn();
    vi.stubGlobal(
      "IntersectionObserver",
      class {
        constructor(c: IntersectionObserverCallback) {
          cb = c;
        }
        observe() {}
        disconnect = disconnect;
      },
    );
    const seen: boolean[] = [];
    const stop = watchVisibility(document.body, (v) => seen.push(v));
    cb([{ isIntersecting: false }] as IntersectionObserverEntry[], {} as IntersectionObserver);
    cb([{ isIntersecting: true }] as IntersectionObserverEntry[], {} as IntersectionObserver);
    expect(seen).toEqual([false, true]);
    stop();
    expect(disconnect).toHaveBeenCalled();
  });

  it("treats the element as visible when IntersectionObserver is missing", () => {
    vi.stubGlobal("IntersectionObserver", undefined);
    const onChange = vi.fn();
    watchVisibility(document.body, onChange)();
    expect(onChange).not.toHaveBeenCalled();
  });
});
