import type { components } from "@/lib/api-types";

export type VenueOut = components["schemas"]["VenueOut"];

export type VenueProfile = {
  field: number[];
  outer: number[];
};

export type VenueData = {
  prof: VenueProfile;
  buildings?: number[][];
  water?: Array<Array<string | number>>;
  rails?: number[][];
  roads?: number[][];
  grounds?: Array<Array<string | number>>;
  src?: {
    field?: number | string | null;
    outline?: string | null;
    notes?: string[];
  };
};

export type LoadVenueOptions = {
  has3d?: boolean;
  dataUrl?: string;
  signal?: AbortSignal;
};

function isValidVenueData(value: unknown): value is VenueData {
  if (!value || typeof value !== "object") return false;
  const prof = (value as { prof?: unknown }).prof;
  if (!prof || typeof prof !== "object") return false;
  const field = (prof as { field?: unknown }).field;
  const outer = (prof as { outer?: unknown }).outer;
  return (
    Array.isArray(field) &&
    field.length > 0 &&
    field.every((n) => typeof n === "number" && Number.isFinite(n)) &&
    Array.isArray(outer) &&
    outer.length > 0 &&
    outer.every((n) => typeof n === "number" && Number.isFinite(n))
  );
}

/**
 * Load a venue's geometry JSON from `/venues/<key>.json` (or `venue.data_url`).
 * Returns `null` when `has_3d` is false or the fetch fails.
 */
export async function loadVenue(
  keyOrVenue: string | Pick<VenueOut, "key" | "has_3d" | "data_url">,
  opts?: LoadVenueOptions,
): Promise<VenueData | null> {
  let url: string;
  if (typeof keyOrVenue === "string") {
    if (opts?.has3d === false) return null;
    url = opts?.dataUrl ?? `/venues/${encodeURIComponent(keyOrVenue)}.json`;
  } else {
    if (!keyOrVenue.has_3d) return null;
    url =
      opts?.dataUrl ??
      keyOrVenue.data_url ??
      `/venues/${encodeURIComponent(keyOrVenue.key)}.json`;
  }

  try {
    const res = await fetch(url, { signal: opts?.signal });
    if (!res.ok) return null;
    const json: unknown = await res.json();
    return isValidVenueData(json) ? json : null;
  } catch {
    return null;
  }
}
