"use client";

import { ArrowLeftRight } from "lucide-react";
import { TEAM_BY_CODE } from "./teams";

export type TeamPickerProps = {
  teamCodes: string[];
  team1: string;
  team2: string;
  onChange: (team1: string, team2: string) => void;
};

export function TeamPicker({
  teamCodes,
  team1,
  team2,
  onChange,
}: TeamPickerProps) {
  function handleTeam1Change(next: string) {
    if (next === team2) {
      onChange(next, team1);
    } else {
      onChange(next, team2);
    }
  }

  function handleTeam2Change(next: string) {
    if (next === team1) {
      onChange(team2, next);
    } else {
      onChange(team1, next);
    }
  }

  const t1Meta = TEAM_BY_CODE[team1];
  const t2Meta = TEAM_BY_CODE[team2];

  return (
    <div className="grid grid-cols-[1fr_auto_1fr] items-end gap-2">
      <div className="flex flex-col gap-1">
        <label htmlFor="team1-select" className="text-xs font-bold uppercase tracking-wider text-white/90">
          Team 1
        </label>
        <div className="relative flex items-center">
          {t1Meta && (
            <span
              aria-hidden="true"
              className="pointer-events-none absolute left-2.5 size-3 rounded-full border border-white/60"
              style={{ backgroundColor: t1Meta.primary }}
            />
          )}
          <select
            id="team1-select"
            aria-label="Team 1"
            value={team1}
            onChange={(e) => handleTeam1Change(e.target.value)}
            className="min-h-[44px] w-full cursor-pointer rounded-xl border-2 border-white/40 bg-[#143524] py-2 pr-3 pl-7 text-sm font-bold text-white"
          >
            {teamCodes.map((code) => (
              <option key={code} value={code} className="bg-[#143524] text-white">
                {code} — {TEAM_BY_CODE[code]?.name ?? code}
              </option>
            ))}
          </select>
        </div>
      </div>

      <button
        type="button"
        onClick={() => onChange(team2, team1)}
        aria-label="Swap teams"
        className="inline-flex min-h-[44px] min-w-[44px] cursor-pointer items-center justify-center rounded-xl border-2 border-white/40 bg-[#143524] text-white hover:bg-white/15"
      >
        <ArrowLeftRight className="size-4" aria-hidden="true" />
      </button>

      <div className="flex flex-col gap-1">
        <label htmlFor="team2-select" className="text-right text-xs font-bold uppercase tracking-wider text-white/90">
          Team 2
        </label>
        <div className="relative flex items-center">
          {t2Meta && (
            <span
              aria-hidden="true"
              className="pointer-events-none absolute left-2.5 size-3 rounded-full border border-white/60"
              style={{ backgroundColor: t2Meta.primary }}
            />
          )}
          <select
            id="team2-select"
            aria-label="Team 2"
            value={team2}
            onChange={(e) => handleTeam2Change(e.target.value)}
            className="min-h-[44px] w-full cursor-pointer rounded-xl border-2 border-white/40 bg-[#143524] py-2 pr-3 pl-7 text-sm font-bold text-white"
          >
            {teamCodes.map((code) => (
              <option key={code} value={code} className="bg-[#143524] text-white">
                {code} — {TEAM_BY_CODE[code]?.name ?? code}
              </option>
            ))}
          </select>
        </div>
      </div>
    </div>
  );
}
