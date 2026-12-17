"use client";

import { useSyncExternalStore } from "react";
import type { VenueData } from "./venueData";

const KEY = "ground3d";
const EVENT = "ground3d-change";

let webglOk: boolean | undefined;

/** WebGL is probed once per page: every probe would otherwise leak a GL context. */
function hasWebGL(): boolean {
  if (webglOk !== undefined) return webglOk;
  try {
    const c = document.createElement("canvas");
    webglOk = !!(c.getContext("webgl2") || c.getContext("webgl"));
  } catch {
    webglOk = false;
  }
  return webglOk;
}

export function resetGroundSupportCache() {
  webglOk = undefined;
}

function reducedMotion(): boolean {
  return (
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches
  );
}

function switchedOff(): boolean {
  try {
    return window.localStorage.getItem(KEY) === "off";
  } catch {
    return false;
  }
}

/** "unsupported" | "off" | "on", as a primitive so useSyncExternalStore stays stable. */
function snapshot(): "unsupported" | "off" | "on" {
  if (!hasWebGL() || reducedMotion()) return "unsupported";
  return switchedOff() ? "off" : "on";
}

function subscribe(cb: () => void) {
  window.addEventListener(EVENT, cb);
  window.addEventListener("storage", cb);
  const mq =
    typeof window.matchMedia === "function"
      ? window.matchMedia("(prefers-reduced-motion: reduce)")
      : null;
  mq?.addEventListener?.("change", cb);
  return () => {
    window.removeEventListener(EVENT, cb);
    window.removeEventListener("storage", cb);
    mq?.removeEventListener?.("change", cb);
  };
}

const serverSnapshot = () => "unsupported" as const;

/** The user's 3D switch, or `supported: false` when 3D can never run here. */
export function useGroundPref(): { supported: boolean; on: boolean } {
  const s = useSyncExternalStore(subscribe, snapshot, serverSnapshot);
  return { supported: s !== "unsupported", on: s === "on" };
}

export function setGroundPref(on: boolean) {
  try {
    window.localStorage.setItem(KEY, on ? "on" : "off");
  } catch {
    // storage blocked: the switch still works for this render via the event
  }
  window.dispatchEvent(new Event(EVENT));
}

export function useGroundMode(venue: VenueData | null): "3d" | "2d" {
  const { on } = useGroundPref();
  return on && venue ? "3d" : "2d";
}
