"use client";

import dynamic from "next/dynamic";
import { useEffect, useState } from "react";
import { GroundToggle } from "./GroundToggle";
import { STYLES, type VenueStyle } from "./styles";
import type { GroundSlotContext } from "./types";
import { useGroundMode } from "./useGroundMode";
import type { VenueData } from "./venueData";

// three.js and the r3f scene load only when the 3D ground is first shown.
const Ground3D = dynamic(() => import("./Ground3D").then((m) => m.Ground3D), {
  ssr: false,
  loading: () => (
    <div
      role="status"
      className="grid aspect-[344/330] w-full place-items-center rounded-2xl bg-[#143524]/90 text-sm font-bold text-white"
    >
      Loading the 3D ground…
    </div>
  ),
});

/** How long to keep showing the old ground while a new venue's data loads. */
const LOAD_GRACE_MS = 3000;

/**
 * The match screen's ground: the 3D view when it can run, otherwise the 2D
 * field MatchScreen supplies as `fallback`, plus the on/off switch.
 */
export function GroundSlot({
  venueKey,
  venue,
  fieldingXI,
  ballT,
  fallback,
  fieldingColor,
  battingColor,
}: GroundSlotContext) {
  const style: VenueStyle | undefined = STYLES[venueKey];

  // Keep the last loaded venue on screen while the next one loads, so the
  // camera can fly to it instead of the scene being torn down and rebuilt.
  const [shown, setShown] = useState<{ venue: VenueData; style: VenueStyle } | null>(null);
  if (venue && style && shown?.venue !== venue) setShown({ venue, style });

  const [gaveUp, setGaveUp] = useState<string | null>(null);
  // A give-up only counts for the venue that timed out, and only until its data arrives.
  if (gaveUp !== null && (venue || gaveUp !== venueKey)) setGaveUp(null);
  useEffect(() => {
    if (venue) return;
    const t = setTimeout(() => setGaveUp(venueKey), LOAD_GRACE_MS);
    return () => clearTimeout(t);
  }, [venue, venueKey]);

  const failed = !style || (!venue && gaveUp === venueKey);
  const mode = useGroundMode(failed ? null : (shown?.venue ?? null));

  return (
    <div className="flex flex-col gap-2">
      {mode === "3d" && shown ? (
        <Ground3D
          venue={shown.venue}
          style={shown.style}
          fieldingXI={fieldingXI}
          ballT={ballT}
          fielderColor={fieldingColor}
          battingColor={battingColor}
        />
      ) : (
        fallback
      )}
      <div className="flex justify-end">
        <GroundToggle />
      </div>
    </div>
  );
}
