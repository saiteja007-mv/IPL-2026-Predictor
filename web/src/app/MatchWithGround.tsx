"use client";

import { GroundSlot } from "@/ground/GroundSlot";
import { MatchScreen } from "@/match/MatchScreen";

// A client component, because the render prop is a function and cannot cross
// the server boundary from page.tsx.
export function MatchWithGround() {
  return <MatchScreen groundSlot={(ctx) => <GroundSlot {...ctx} />} />;
}
