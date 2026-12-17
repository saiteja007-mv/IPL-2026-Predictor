"use client";

import { AlertCircle } from "lucide-react";
import { TEAM_BY_CODE } from "./teams";

export type ScoreBarProps = {
  team1: string;
  team2: string;
  t1Prob?: number;
  venueLabel: string;
  venueCity?: string;
  loading?: boolean;
  warnings?: string[];
};

export function ScoreBar({
  team1,
  team2,
  t1Prob,
  venueLabel,
  venueCity,
  loading = false,
  warnings = [],
}: ScoreBarProps) {
  const p1 =
    t1Prob !== undefined && Number.isFinite(t1Prob)
      ? Math.round(t1Prob * 100)
      : null;
  const p2 = p1 !== null ? 100 - p1 : null;

  const t1Meta = TEAM_BY_CODE[team1];
  const t2Meta = TEAM_BY_CODE[team2];

  return (
    <div className="flex flex-col gap-2" aria-busy={loading || undefined}>
      <div className="grid grid-cols-[1fr_auto_1fr] items-center gap-3 rounded-2xl bg-[#143524]/90 px-4 py-3 shadow-md">
        {/* Team 1 probability */}
        <div className="flex items-baseline gap-2">
          <span
            className="font-[family-name:var(--font-display)] text-5xl leading-none font-black tracking-tight text-white tabular-nums"
            data-testid="score-team1"
          >
            {p1 !== null ? `${p1}%` : "–"}
          </span>
          <span
            className="rounded-md px-2 py-0.5 text-sm font-bold"
            style={{
              backgroundColor: t1Meta?.primary ?? "#0A4DA2",
              color: t1Meta?.text ?? "#FFFFFF",
            }}
          >
            {team1}
          </span>
        </div>

        {/* Center venue info */}
        <div className="max-w-[160px] text-center text-xs leading-snug text-white/90">
          <div className="font-bold">{venueLabel}</div>
          {venueCity && <div className="text-white/75">{venueCity}</div>}
          {loading && (
            <div className="mt-0.5 text-[11px] font-bold text-[#FFD60A]">
              Updating…
            </div>
          )}
        </div>

        {/* Team 2 probability */}
        <div className="flex items-baseline justify-end gap-2">
          <span
            className="rounded-md px-2 py-0.5 text-sm font-bold"
            style={{
              backgroundColor: t2Meta?.primary ?? "#F9C80E",
              color: t2Meta?.text ?? "#111111",
            }}
          >
            {team2}
          </span>
          <span
            className="font-[family-name:var(--font-display)] text-5xl leading-none font-black tracking-tight text-white tabular-nums"
            data-testid="score-team2"
          >
            {p2 !== null ? `${p2}%` : "–"}
          </span>
        </div>
      </div>

      {/* Prediction warnings (e.g. No wicketkeeper, unknown player stats) */}
      {warnings.length > 0 && (
        <ul
          aria-label="Match warnings"
          className="flex flex-col gap-1.5 rounded-xl bg-[#1F3B4D]/95 px-3.5 py-2.5 text-xs text-white"
        >
          {warnings.map((w, idx) => (
            <li key={`${idx}-${w}`} className="flex items-start gap-2">
              <AlertCircle
                className="mt-0.5 size-3.5 shrink-0 text-[#FFD60A]"
                aria-hidden="true"
              />
              <span>{w}</span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
