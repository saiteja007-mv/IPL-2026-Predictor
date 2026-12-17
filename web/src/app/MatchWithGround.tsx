"use client";

import { GroundSlot } from "@/ground/GroundSlot";
import { MatchScreen, type MatchData } from "@/match/MatchScreen";

// A client component, because the render prop is a function and cannot cross
// the server boundary from page.tsx.
export function MatchWithGround({ initialData }: { initialData?: MatchData | null }) {
  return (
    <MatchScreen
      initialData={initialData}
      groundSlot={(ctx) => <GroundSlot {...ctx} />}
    />
  );
}
