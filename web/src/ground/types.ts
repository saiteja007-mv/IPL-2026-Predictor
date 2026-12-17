import type { ReactNode } from "react";
import type { VenueData } from "./venueData";

/** What MatchScreen hands to its `groundSlot` render prop. */
export type GroundSlotContext = {
  venueKey: string;
  /** Geometry for `venueKey`, or null while it loads or when it has none. */
  venue: VenueData | null;
  fieldingXI: string[];
  /** 0 is team 1's end, 1 is team 2's end. */
  ballT: number;
  /** The 2D field, ready to render when the slot has no 3D view to show. */
  fallback: ReactNode;
  /** Fielding team's primary colour, for the fielders' shirts. */
  fieldingColor?: string;
  /** Batting team's primary colour, for the two batters. */
  battingColor?: string;
};
