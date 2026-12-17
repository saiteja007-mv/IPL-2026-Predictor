"use client";

import type { TossDecision } from "./state";

export type DecisionToggleProps = {
  decision: TossDecision;
  onChange: (decision: TossDecision) => void;
  labelledBy?: string;
};

const OPTIONS: ReadonlyArray<{ value: TossDecision; label: string }> = [
  { value: "bat", label: "Bat" },
  { value: "field", label: "Bowl" },
];

export function DecisionToggle({
  decision,
  onChange,
  labelledBy,
}: DecisionToggleProps) {
  return (
    <div
      role="group"
      aria-labelledby={labelledBy}
      aria-label={labelledBy ? undefined : "Toss decision"}
      className="inline-flex rounded-full border-2 border-white bg-[#143524]"
    >
      {OPTIONS.map((opt, idx) => {
        const active = decision === opt.value;
        const cornerClass = idx === 0 ? "rounded-l-full" : "rounded-r-full";
        return (
          <button
            key={opt.value}
            type="button"
            aria-pressed={active}
            onClick={() => onChange(opt.value)}
            className={[
              "focus-visible:relative focus-visible:z-10 min-h-[44px] min-w-[64px] cursor-pointer px-4 text-sm font-bold transition-colors",
              cornerClass,
              active
                ? "card-focus bg-white text-[#143524]"
                : "bg-transparent text-white hover:bg-white/15",
            ].join(" ")}
          >
            {opt.label}
          </button>
        );
      })}
    </div>
  );
}
