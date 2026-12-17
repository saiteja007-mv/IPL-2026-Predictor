"use client";

import { setGroundPref, useGroundPref } from "./useGroundMode";

/** Switches the 3D ground on or off; hidden where 3D can never run. */
export function GroundToggle() {
  const { supported, on } = useGroundPref();
  if (!supported) return null;
  return (
    <button
      type="button"
      onClick={() => setGroundPref(!on)}
      className="card-focus inline-flex min-h-[44px] min-w-[44px] cursor-pointer items-center justify-center rounded-xl border-2 border-white/40 bg-[#143524]/90 px-4 text-sm font-extrabold text-white hover:bg-[#143524]"
    >
      {on ? "3D on" : "3D off"}
    </button>
  );
}
