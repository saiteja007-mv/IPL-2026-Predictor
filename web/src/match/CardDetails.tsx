"use client";

import { XIcon } from "lucide-react";
import {
  Dialog,
  DialogClose,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { getRoleMeta } from "./PlayerCard";
import type { PlayerOut } from "./state";

export function formatStatsSource(source: string): string {
  switch (source) {
    case "ipl":
      return "IPL";
    case "t20_career":
      return "T20 career";
    case "state_league":
      return "State league";
    default:
      return "No stats found";
  }
}

function fmtNum(v: number | null | undefined, digits = 0): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "–";
  return digits > 0 ? v.toFixed(digits) : String(Math.round(v));
}

export type CardDetailsProps = {
  player: PlayerOut | null;
  open: boolean;
  onOpenChange: (open: boolean) => void;
};

export function CardDetails({
  player,
  open,
  onOpenChange,
}: CardDetailsProps) {
  if (!player) return null;

  const role = getRoleMeta(player.role);
  const sourceLabel = formatStatsSource(player.stats_source);

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent
        showCloseButton={false}
        className="max-w-md border-2 border-[#0D1B24]/15 bg-white p-5 text-[#0D1B24]"
      >
        <div className="flex items-start justify-between gap-3">
          <DialogHeader className="text-left">
            <DialogTitle className="font-[family-name:var(--font-heading)] text-xl font-extrabold text-[#0D1B24]">
              {player.name}
            </DialogTitle>
            <DialogDescription className="flex flex-wrap items-center gap-2 text-sm text-[#334155]">
              <span
                className="inline-block size-2.5 rounded-full"
                style={{ backgroundColor: role.color }}
                aria-hidden="true"
              />
              <span className="font-bold text-[#0D1B24]">{role.label}</span>
              {player.overseas && (
                <span className="rounded-full border border-[#334155] px-1.5 py-0.5 text-xs font-bold text-[#334155]">
                  OS
                </span>
              )}
              <span>Overall: {fmtNum(player.rating)}</span>
            </DialogDescription>
          </DialogHeader>

          <DialogClose
            aria-label="Close"
            className="light-surface-focus inline-flex min-h-[44px] min-w-[44px] shrink-0 cursor-pointer items-center justify-center rounded-lg border border-[#0D1B24]/20 bg-white text-[#0D1B24] hover:bg-slate-100"
          >
            <XIcon className="size-5" aria-hidden="true" />
          </DialogClose>
        </div>

        <dl className="grid grid-cols-2 gap-3 rounded-xl bg-slate-50 p-3.5 text-sm">
          <div>
            <dt className="text-xs font-bold text-[#475569]">Matches</dt>
            <dd className="text-base font-extrabold tabular-nums text-[#0D1B24]">
              {fmtNum(player.stats.matches)}
            </dd>
          </div>
          <div>
            <dt className="text-xs font-bold text-[#475569]">Batting SR</dt>
            <dd className="text-base font-extrabold tabular-nums text-[#0D1B24]">
              {fmtNum(player.stats.batting_sr, 1)}
            </dd>
          </div>
          <div>
            <dt className="text-xs font-bold text-[#475569]">Avg runs</dt>
            <dd className="text-base font-extrabold tabular-nums text-[#0D1B24]">
              {fmtNum(player.stats.avg_runs, 1)}
            </dd>
          </div>
          <div>
            <dt className="text-xs font-bold text-[#475569]">Bowling econ</dt>
            <dd className="text-base font-extrabold tabular-nums text-[#0D1B24]">
              {fmtNum(player.stats.bowling_econ, 2)}
            </dd>
          </div>
          <div>
            <dt className="text-xs font-bold text-[#475569]">Wickets</dt>
            <dd className="text-base font-extrabold tabular-nums text-[#0D1B24]">
              {fmtNum(player.stats.wickets)}
            </dd>
          </div>
          <div>
            <dt className="text-xs font-bold text-[#475569]">Bat / Bowl</dt>
            <dd className="text-base font-extrabold tabular-nums text-[#0D1B24]">
              {fmtNum(player.batting_rating)} / {fmtNum(player.bowling_rating)}
            </dd>
          </div>
        </dl>

        <p className="text-xs font-bold text-[#334155]">
          Source: <span className="text-[#0D1B24]">{sourceLabel}</span>
        </p>

        <DialogFooter className="-mx-5 -mb-5 rounded-b-xl border-t border-slate-200 bg-slate-50 px-5 py-3">
          <DialogClose className="light-surface-focus inline-flex min-h-[44px] cursor-pointer items-center justify-center rounded-lg bg-[#0D1B24] px-4 text-sm font-bold text-white hover:bg-[#1E293B]">
            Close
          </DialogClose>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
