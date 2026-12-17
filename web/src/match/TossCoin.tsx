"use client";

import { useState } from "react";

export type TossCoinProps = {
  winner: string;
  onFlip: () => void;
  className?: string;
};

function prefersReducedMotion(): boolean {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
    return false;
  }
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

export function TossCoin({ winner, onFlip, className = "" }: TossCoinProps) {
  const [flipTick, setFlipTick] = useState(0);

  function handleClick() {
    if (!prefersReducedMotion()) {
      setFlipTick((n) => n + 1);
    }
    onFlip();
  }

  return (
    <button
      key={flipTick}
      type="button"
      onClick={handleClick}
      aria-label={`Toss won by ${winner}. Change toss winner`}
      className={[
        "inline-flex min-h-[54px] min-w-[54px] items-center justify-center rounded-full",
        "border-[3px] border-[#E8C468] bg-[#D4A537] text-[#1F1400] shadow-md",
        "font-[family-name:var(--font-display)] text-xl font-black tracking-wide uppercase",
        "cursor-pointer select-none",
        flipTick > 0 ? "coin-flip" : "",
        className,
      ]
        .filter(Boolean)
        .join(" ")}
    >
      {winner}
    </button>
  );
}
