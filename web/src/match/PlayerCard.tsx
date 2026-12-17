"use client";

import type { KeyboardEvent } from "react";
import type { PlayerOut } from "./state";

export const ROLE_META: Record<string, { color: string; label: string }> = {
  BAT: { color: "#F2B705", label: "Bat" },
  WK: { color: "#9B7BE0", label: "Keeper" },
  AR: { color: "#3DBE8B", label: "All-round" },
  PACE: { color: "#4AA3DF", label: "Pace" },
  SPIN: { color: "#E07B9B", label: "Spin" },
  BOWL: { color: "#4AA3DF", label: "Bowl" },
};

export function splitPlayerName(fullName: string): {
  firstName: string;
  lastName: string;
} {
  const parts = fullName.trim().split(/\s+/);
  if (parts.length <= 1) {
    return { firstName: "", lastName: parts[0] ?? "" };
  }
  return {
    firstName: parts[0],
    lastName: parts.slice(1).join(" "),
  };
}

export function getRoleMeta(role: string): { color: string; label: string } {
  return ROLE_META[role.toUpperCase()] ?? { color: "#64748B", label: role };
}

export type PlayerCardProps = {
  player: PlayerOut;
  selected?: boolean;
  isImpact?: boolean;
  recommended?: boolean;
  shake?: boolean | "a" | "b";
  onShakeEnd?: () => void;
  nameId?: string;
  onSelect: () => void;
};

export function PlayerCard({
  player,
  selected = false,
  isImpact = false,
  recommended = false,
  shake = false,
  onShakeEnd,
  nameId,
  onSelect,
}: PlayerCardProps) {
  const { firstName, lastName } = splitPlayerName(player.name);
  const { color, label } = getRoleMeta(player.role);
  const ratingText =
    player.rating !== null && player.rating !== undefined
      ? String(Math.round(player.rating))
      : "–";

  function handleKeyDown(e: KeyboardEvent<HTMLButtonElement>) {
    if (e.key === "Enter") {
      e.preventDefault();
      onSelect();
    }
  }

  const shakeClass =
    shake === "a"
      ? "card-shake-a"
      : shake === "b"
        ? "card-shake-b"
        : shake
          ? "card-shake"
          : "";

  return (
    <button
      type="button"
      onClick={onSelect}
      onKeyDown={handleKeyDown}
      onAnimationEnd={(e) => {
        if (shake && e.target === e.currentTarget) {
          onShakeEnd?.();
        }
      }}
      aria-pressed={selected}
      data-role={player.role}
      style={{ borderLeftColor: color }}
      className={[
        "card-focus relative flex min-h-[76px] min-w-0 flex-1 cursor-pointer flex-col justify-between",
        "rounded-l-lg border-l-[6px] bg-white px-2.5 py-2 text-left font-[family-name:var(--font-heading)] text-[#0D1B24]",
        "transition-transform focus-visible:relative focus-visible:z-10",
        selected ? "-translate-y-0.5 ring-3 ring-[#FFD166]" : "",
        shakeClass,
      ]
        .filter(Boolean)
        .join(" ")}
    >
      <div className="w-full min-w-0 pr-7">
        <span id={nameId} className="sr-only">
          {player.name}
        </span>
        {firstName && (
          <span
            aria-hidden="true"
            className="block truncate text-[11px] leading-tight font-medium text-[#334155]"
          >
            {firstName}
          </span>
        )}
        <span
          aria-hidden="true"
          className="block truncate text-[15px] leading-tight font-extrabold text-[#0D1B24]"
        >
          {lastName}
        </span>
      </div>

      {player.overseas && (
        <span
          className="absolute top-1.5 right-1.5 inline-flex size-5 items-center justify-center rounded-full border border-[#334155] text-[9px] font-extrabold text-[#334155]"
          title="Overseas player"
        >
          OS
        </span>
      )}

      <div className="mt-1.5 flex w-full min-w-0 items-end justify-between gap-1">
        <span className="min-w-0 truncate text-[11px] font-bold text-[#334155]">
          {label}
        </span>
        <span className="shrink-0 text-lg leading-none font-black tabular-nums text-[#0D1B24]">
          {ratingText}
        </span>
      </div>

      {(recommended || isImpact) && (
        <div className="mt-1.5 flex w-full min-w-0 flex-wrap gap-1">
          {recommended && (
            <span className="inline-block max-w-full truncate rounded bg-[#0F5132] px-1.5 py-0.5 text-[10px] leading-none font-extrabold text-white">
              Recommended
            </span>
          )}
          {isImpact && (
            <span className="inline-block max-w-full truncate rounded bg-[#FFD166] px-1.5 py-0.5 text-[10px] leading-none font-extrabold text-[#1F1400]">
              Impact
            </span>
          )}
        </div>
      )}
    </button>
  );
}
