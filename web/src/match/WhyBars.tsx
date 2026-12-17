"use client";

import type { components } from "@/lib/api-types";
import { TEAM_BY_CODE } from "./teams";

export type FactorOut = components["schemas"]["FactorOut"];

/** Bar track on the #1F3B4D panel (white at 15%). */
export const BAR_TRACK = "#415868";
/**
 * Dark team colours (GT, KKR) sit at about 2:1 on the track, under the 3:1 WCAG 1.4.11 asks of a
 * graphic. Every bar gets this edge so it stands out whatever the team colour is.
 */
export const BAR_OUTLINE = "#FFFFFF";

export type WhyBarsProps = {
  factors: FactorOut[];
  team1Code: string;
  team2Code: string;
};

export function WhyBars({ factors, team1Code, team2Code }: WhyBarsProps) {
  if (factors.length === 0) return null;

  const sorted = [...factors].sort(
    (a, b) => Math.abs(b.contribution) - Math.abs(a.contribution),
  );
  const maxAbs = Math.max(
    ...sorted.map((f) => Math.abs(f.contribution)),
    0.01,
  );

  const t1Color = TEAM_BY_CODE[team1Code]?.primary ?? "#0A4DA2";
  const t1Text = TEAM_BY_CODE[team1Code]?.text ?? "#FFFFFF";
  const t2Color = TEAM_BY_CODE[team2Code]?.primary ?? "#F9C80E";
  const t2Text = TEAM_BY_CODE[team2Code]?.text ?? "#111111";

  return (
    <section
      aria-label="Why the model leans this way"
      className="rounded-2xl bg-[#1F3B4D] p-4 text-white shadow-md"
    >
      <div className="mb-3 flex items-center justify-between gap-2">
        <h2 className="font-[family-name:var(--font-heading)] text-base font-extrabold tracking-tight">
          Why this edge
        </h2>
        <div className="flex items-center gap-3 text-xs font-bold">
          <span className="inline-flex items-center gap-1">
            <span
              aria-hidden="true"
              className="inline-block size-2.5 rounded-full"
              style={{ backgroundColor: t1Color }}
            />
            ← {team1Code}
          </span>
          <span className="inline-flex items-center gap-1">
            {team2Code} →
            <span
              aria-hidden="true"
              className="inline-block size-2.5 rounded-full"
              style={{ backgroundColor: t2Color }}
            />
          </span>
        </div>
      </div>

      <ul className="flex flex-col gap-3">
        {sorted.map((factor) => {
          const helpsTeam1 = factor.contribution > 0;
          const helpsTeam2 = factor.contribution < 0;
          const pct = Math.min(
            100,
            Math.max(
              Math.abs(factor.contribution) > 0.001 ? 8 : 0,
              Math.round((Math.abs(factor.contribution) / maxAbs) * 100),
            ),
          );
          const teamCode = helpsTeam1
            ? team1Code
            : helpsTeam2
              ? team2Code
              : "Even";
          const badgeBg = helpsTeam1
            ? t1Color
            : helpsTeam2
              ? t2Color
              : "#334E61";
          const badgeFg = helpsTeam1
            ? t1Text
            : helpsTeam2
              ? t2Text
              : "#FFFFFF";

          return (
            <li
              key={factor.key}
              data-factor-key={factor.key}
              className="flex flex-col gap-1"
            >
              <div className="flex items-center justify-between gap-2 text-sm">
                <span className="font-bold text-white">{factor.label}</span>
                <span
                  className="rounded px-1.5 py-0.5 text-xs font-bold"
                  style={{ backgroundColor: badgeBg, color: badgeFg }}
                >
                  {teamCode}
                </span>
              </div>

              <div
                className="grid grid-cols-[1fr_2px_1fr] items-center gap-0.5"
                aria-hidden="true"
              >
                {/* Team 1 side (bar grows leftward from center) */}
                <div className="flex h-3 justify-end overflow-hidden rounded-l-full"
                  style={{ backgroundColor: BAR_TRACK }}>
                  {helpsTeam1 && (
                    <div
                      data-bar-side="team1"
                      className="h-full rounded-l-full"
                      style={{
                        width: `${pct}%`,
                        backgroundColor: t1Color,
                        border: `2px solid ${BAR_OUTLINE}`,
                      }}
                    />
                  )}
                </div>

                {/* Center axis */}
                <div className="h-4 w-0.5 bg-white/60" />

                {/* Team 2 side (bar grows rightward from center) */}
                <div className="flex h-3 justify-start overflow-hidden rounded-r-full"
                  style={{ backgroundColor: BAR_TRACK }}>
                  {helpsTeam2 && (
                    <div
                      data-bar-side="team2"
                      className="h-full rounded-r-full"
                      style={{
                        width: `${pct}%`,
                        backgroundColor: t2Color,
                        border: `2px solid ${BAR_OUTLINE}`,
                      }}
                    />
                  )}
                </div>
              </div>
            </li>
          );
        })}
      </ul>
    </section>
  );
}
