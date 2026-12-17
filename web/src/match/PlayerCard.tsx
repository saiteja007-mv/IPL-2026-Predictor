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
        "rounded-l-lg border-l-[6px] bg-white px-2 py-2 text-left font-[family-name:var(--font-heading)] text-[#0D1B24] sm:px-2.5",
        "transition-transform focus-visible:relative focus-visible:z-10",
        selected ? "-translate-y-0.5 ring-3 ring-[#FFD166]" : "",
        shakeClass,
      ]
        .filter(Boolean)
        .join(" ")}
    >
      <div className="w-full min-w-0">
        <span id={nameId} className="sr-only">
          {player.name}
        </span>
        {(firstName || player.overseas) && (
          <div className="flex w-full min-w-0 items-center justify-between gap-1">
            {firstName ? (
              <span
                aria-hidden="true"
                className="min-w-0 flex-1 truncate text-[11px] leading-tight font-medium text-[#334155]"
              >
                {firstName}
              </span>
            ) : (
              <span aria-hidden="true" />
            )}
            {player.overseas && (
              <span
                className="inline-flex size-5 shrink-0 items-center justify-center rounded-full border border-[#334155] text-[9px] font-extrabold text-[#334155]"
                title="Overseas player"
              >
                OS
              </span>
            )}
          </div>
        )}
        <span
          aria-hidden="true"
          className="mt-0.5 line-clamp-2 break-words text-[14px] leading-snug font-extrabold text-[#0D1B24] sm:text-[15px] sm:leading-tight"
        >
          {lastName}
        </span>
      </div>

      <div className="mt-1.5 flex w-full min-w-0 flex-wrap items-end justify-between gap-x-1 gap-y-0.5">
        <span className="min-w-0 break-words text-[11px] leading-tight font-bold text-[#334155]">
          {label}
        </span>
        <span className="ml-auto shrink-0 text-lg leading-none font-black tabular-nums text-[#0D1B24]">
          {ratingText}
        </span>
      </div>

      {(recommended || isImpact) && (
        <div className="mt-1.5 flex w-full min-w-0 flex-col items-start gap-1">
          {recommended && (
            <span className="inline-block max-w-full rounded bg-[#0F5132] px-1 py-0.5 text-[10px] leading-tight font-bold tracking-tight text-white sm:px-1.5">
              Recommended
            </span>
          )}
          {isImpact && (
            <span className="inline-block max-w-full rounded bg-[#FFD166] px-1 py-0.5 text-[10px] leading-tight font-bold tracking-tight text-[#1F1400] sm:px-1.5">
              Impact
            </span>
          )}
        </div>
      )}
    </button>
  );
}
