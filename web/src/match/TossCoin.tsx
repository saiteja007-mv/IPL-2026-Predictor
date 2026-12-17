"use client";

import { useState, type KeyboardEvent } from "react";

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
  const [flipPhase, setFlipPhase] = useState<0 | 1 | 2>(0);

  function handleActivate() {
    if (prefersReducedMotion()) {
      setFlipPhase(0);
    } else {
      setFlipPhase((prev) => (prev === 1 ? 2 : 1));
    }
    onFlip();
  }

  function handleKeyDown(e: KeyboardEvent<HTMLButtonElement>) {
    if (e.key === "Enter") {
      e.preventDefault();
      handleActivate();
    }
  }

  const flipClass =
    flipPhase === 1 ? "coin-flip-a" : flipPhase === 2 ? "coin-flip-b" : "";

  return (
    <button
      type="button"
      onClick={handleActivate}
      onKeyDown={handleKeyDown}
      onAnimationEnd={(e) => {
        if (e.target === e.currentTarget) {
          setFlipPhase(0);
        }
      }}
      aria-label={`Toss won by ${winner}. Change toss winner`}
      className={[
        "card-focus focus-visible:relative focus-visible:z-10 inline-flex min-h-[54px] min-w-[54px] items-center justify-center rounded-full",
        "border-[3px] border-[#E8C468] bg-[#D4A537] text-[#1F1400] shadow-md",
        "font-[family-name:var(--font-display)] text-xl font-black tracking-wide uppercase",
        "cursor-pointer select-none",
        flipClass,
        className,
      ]
        .filter(Boolean)
        .join(" ")}
    >
      {winner}
    </button>
  );
}
