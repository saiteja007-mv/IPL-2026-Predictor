"use client";

import { AlertTriangle } from "lucide-react";
import { STALE_PREDICTION } from "./copy";

export type StaleBannerProps = {
  stale: boolean;
  message?: string;
};

export function StaleBanner({
  stale,
  message = STALE_PREDICTION,
}: StaleBannerProps) {
  if (!stale) return null;

  return (
    <div
      role="status"
      className="flex items-center gap-2 rounded-xl border-l-4 border-[#B45309] bg-[#FEF3C7] px-3.5 py-2.5 text-sm font-bold text-[#1F1400] shadow-sm"
    >
      <AlertTriangle className="size-4 shrink-0 text-[#B45309]" aria-hidden="true" />
      <span>{message}</span>
    </div>
  );
}
