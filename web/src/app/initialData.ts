import { cacheLife } from "next/cache";
import type { MatchData } from "@/match/MatchScreen";

/** A stalled API must not hang a build or a revalidation. */
const FETCH_TIMEOUT_MS = 3000;

async function getJson<T>(url: string): Promise<T> {
  const res = await fetch(url, {
    headers: { Accept: "application/json" },
    signal: AbortSignal.timeout(FETCH_TIMEOUT_MS),
  });
  if (!res.ok) throw new Error(`${url} answered ${res.status}`);
  return (await res.json()) as T;
}

async function fetchMatchData(base: string): Promise<MatchData> {
  "use cache";
  // Expires within the hour: the page skips its client fetch, so a stale entry is what visitors see.
  cacheLife({ stale: 300, revalidate: 1800, expire: 3600 });
  const [squads, venues] = await Promise.all([
    getJson<MatchData["squads"]>(`${base}/squads`),
    getJson<MatchData["venues"]>(`${base}/venues`),
  ]);
  return { squads, venues };
}

/**
 * Called when the API could not be reached. The page's cache lifetime is the shortest of the caches
 * it touched, so this keeps the data-less page from being served for the full hour: it is rebuilt
 * within a minute and tries the API again. (The failed fetch itself is never cached: the error
 * escapes `fetchMatchData`.)
 */
async function expireSoon(): Promise<null> {
  "use cache";
  cacheLife({ stale: 300, revalidate: 300, expire: 300 });
  return null;
}

/**
 * Squads and venues for the first paint. Rendered into the page on the server
 * so the match screen shows without waiting for JavaScript and two round
 * trips (what keeps Largest Contentful Paint inside budget on mobile). Null
 * when the API is not reachable here: the client then fetches as before.
 */
export async function loadMatchData(): Promise<MatchData | null> {
  const base = (process.env.NEXT_PUBLIC_API_URL ?? "").replace(/\/$/, "");
  if (!base) return null;
  try {
    return await fetchMatchData(base);
  } catch (err) {
    console.warn("loadMatchData: falling back to the client fetch:", err);
    return expireSoon();
  }
}
