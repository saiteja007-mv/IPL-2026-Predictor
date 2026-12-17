"use client";

import type { VenueOut } from "./state";

export type VenueStripProps = {
  venues: VenueOut[];
  selectedKey: string;
  onSelect: (venueKey: string) => void;
};

export function VenueStrip({
  venues,
  selectedKey,
  onSelect,
}: VenueStripProps) {
  return (
    <div
      role="group"
      aria-label="Venue"
      className="flex gap-2 overflow-x-auto p-1.5 [scrollbar-width:thin]"
    >
      {venues.map((venue) => {
        const selected = venue.key === selectedKey;
        return (
          <button
            key={venue.key}
            type="button"
            aria-pressed={selected}
            title={`${venue.label}, ${venue.city}`}
            onClick={() => onSelect(venue.key)}
            className={[
              "focus-visible:relative focus-visible:z-10 inline-flex min-h-[44px] min-w-[44px] shrink-0 cursor-pointer items-center gap-1.5 rounded-full border-2 px-4 text-sm font-bold whitespace-nowrap transition-colors",
              selected
                ? "card-focus border-white bg-white text-[#143524] shadow-sm"
                : "border-white/80 bg-[#143524]/75 text-white hover:bg-[#143524]",
            ].join(" ")}
          >
            <span>{venue.label}</span>
          </button>
        );
      })}
    </div>
  );
}
