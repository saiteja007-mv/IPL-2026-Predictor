"use client";

import { useEffect, useState } from "react";

export type LiveRegionProps = {
  team1Name: string;
  team2Name: string;
  t1Prob?: number | null;
};

const ANNOUNCE_DELAY_MS = 600;

export function LiveRegion({
  team1Name,
  team2Name,
  t1Prob,
}: LiveRegionProps) {
  const [announcement, setAnnouncement] = useState("");

  useEffect(() => {
    // No result for this matchup (yet): clear the old sentence rather than leave another matchup's number.
    const known =
      t1Prob !== undefined && t1Prob !== null && Number.isFinite(t1Prob);
    const p = known ? Math.round(t1Prob * 100) : 0;
    const next = known
      ? `${team1Name} ${p} percent, ${team2Name} ${100 - p} percent.`
      : "";
    const timer = setTimeout(() => {
      setAnnouncement(next);
    }, ANNOUNCE_DELAY_MS);

    return () => {
      clearTimeout(timer);
    };
  }, [team1Name, team2Name, t1Prob]);

  return (
    <p
      className="sr-only"
      aria-live="polite"
      aria-atomic="true"
      data-testid="live-region"
    >
      {announcement}
    </p>
  );
}
