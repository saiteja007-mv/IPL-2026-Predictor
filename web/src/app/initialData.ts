import { cacheLife } from "next/cache";
import type { MatchData } from "@/match/MatchScreen";

async function getJson<T>(url: string): Promise<T> {
  const res = await fetch(url, { headers: { Accept: "application/json" } });
  if (!res.ok) throw new Error(`${url} answered ${res.status}`);
  return (await res.json()) as T;
}

async function fetchMatchData(base: string): Promise<MatchData> {
  "use cache";
  cacheLife("hours");
  const [squads, venues] = await Promise.all([
    getJson<MatchData["squads"]>(`${base}/squads`),
    getJson<MatchData["venues"]>(`${base}/venues`),
  ]);
  return { squads, venues };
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
  } catch {
    return null;
  }
}
