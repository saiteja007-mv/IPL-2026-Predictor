"use client";

import { Info, X } from "lucide-react";
import { useId, useState, type KeyboardEvent } from "react";
import { CardDetails } from "./CardDetails";
import { PlayerCard, splitPlayerName } from "./PlayerCard";
import type { PlayerOut, TeamOut } from "./state";

const IMPACT_SLOT = "__impact__";

function prefersReducedMotion(): boolean {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
    return false;
  }
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

export type DeckProps = {
  teamCode: string;
  team: TeamOut;
  xi: string[];
  impactPlayer: string | null;
  recommendedImpact: string | null;
  onSwap: (outPlayer: string, inPlayer: string) => string | undefined;
  onSetImpact: (playerName: string | null) => string | undefined;
};

export function Deck({
  teamCode,
  team,
  xi,
  impactPlayer,
  recommendedImpact,
  onSwap,
  onSetImpact,
}: DeckProps) {
  const baseId = useId();
  const [selected, setSelected] = useState<string | null>(null);
  const [alertMessage, setAlertMessage] = useState<string | null>(null);
  const [statusHint, setStatusHint] = useState<string>(
    "Tap or press Enter on an XI card, then a bench card to swap them.",
  );
  const [shakeTarget, setShakeTarget] = useState<{
    name: string;
    tick: number;
  } | null>(null);
  const [detailsPlayer, setDetailsPlayer] = useState<PlayerOut | null>(null);

  const byName = new Map(team.players.map((p) => [p.name, p]));
  const xiSet = new Set(xi);
  const xiPlayers = xi
    .map((name) => byName.get(name))
    .filter((p): p is PlayerOut => Boolean(p));
  const benchPlayers = team.players.filter((p) => !xiSet.has(p.name));
  const overseasCount = xiPlayers.filter((p) => p.overseas).length;

  function triggerShake(name: string) {
    if (prefersReducedMotion()) {
      setShakeTarget(null);
      return;
    }
    setShakeTarget((prev) => ({ name, tick: (prev?.tick ?? 0) + 1 }));
  }

  function handleSelectXi(name: string) {
    setAlertMessage(null);
    setSelected((prev) => {
      const next = prev === name ? null : name;
      setStatusHint(
        next
          ? `Now pick a bench card to swap ${next} out.`
          : "Tap or press Enter on an XI card, then a bench card to swap them.",
      );
      return next;
    });
  }

  function handleSelectImpactSlot() {
    setAlertMessage(null);
    setSelected((prev) => {
      const next = prev === IMPACT_SLOT ? null : IMPACT_SLOT;
      setStatusHint(
        next
          ? "Now pick a bench card as the impact player."
          : "Tap or press Enter on an XI card, then a bench card to swap them.",
      );
      return next;
    });
  }

  function handleImpactSlotKeyDown(e: KeyboardEvent<HTMLButtonElement>) {
    if (e.key === "Enter") {
      e.preventDefault();
      handleSelectImpactSlot();
    }
  }

  function handleSelectBench(benchName: string) {
    if (selected === null) {
      setAlertMessage(null);
      setStatusHint(
        "Pick a card in the XI or Impact slot first, then a bench card.",
      );
      triggerShake(benchName);
      return;
    }

    if (selected === IMPACT_SLOT) {
      const nextImpact = impactPlayer === benchName ? null : benchName;
      const err = onSetImpact(nextImpact);
      if (err) {
        setAlertMessage(err);
        triggerShake(benchName);
        return;
      }
      setAlertMessage(null);
      setShakeTarget(null);
      setSelected(null);
      setStatusHint(
        nextImpact
          ? `${nextImpact} set as ${teamCode}'s impact player.`
          : `Cleared ${teamCode}'s impact player.`,
      );
      return;
    }

    const err = onSwap(selected, benchName);
    if (err) {
      setAlertMessage(err);
      triggerShake(benchName);
      return;
    }

    setAlertMessage(null);
    setShakeTarget(null);
    setStatusHint(`Swapped ${selected} out for ${benchName}.`);
    setSelected(null);
  }

  const impactLastName = impactPlayer
    ? splitPlayerName(impactPlayer).lastName
    : null;

  return (
    <div className="rounded-2xl bg-[#1F3B4D] p-2.5 text-white shadow-md sm:p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <h2 className="font-[family-name:var(--font-heading)] text-lg font-extrabold tracking-tight">
          {teamCode} Playing XI
        </h2>
        <div
          className="flex items-center gap-2 text-xs font-bold text-white/90"
          aria-label={`Overseas players: ${overseasCount} of 4 used`}
        >
          <span>Overseas</span>
          <span className="flex gap-1" aria-hidden="true">
            {[0, 1, 2, 3].map((i) => (
              <span
                key={i}
                className={[
                  "size-3.5 rounded-full border-2",
                  i < overseasCount
                    ? "border-[#C9D6DF] bg-[#C9D6DF]"
                    : "border-dashed border-[#C9D6DF] bg-transparent",
                ].join(" ")}
              />
            ))}
          </span>
          <span>{overseasCount} of 4 used</span>
        </div>
      </div>

      {/* Playing XI grid + Impact Player slot */}
      <section aria-label={`${teamCode} Playing XI`}>
        <div className="grid grid-cols-2 items-stretch gap-2 lg:grid-cols-3">
          {xiPlayers.map((player, idx) => {
            const nameId = `${baseId}-xi-${idx}`;
            return (
              <div
                key={player.name}
                data-player-tile={player.name}
                className="flex min-w-0 items-stretch rounded-lg bg-white shadow-sm"
              >
                <PlayerCard
                  player={player}
                  selected={selected === player.name}
                  nameId={nameId}
                  onSelect={() => handleSelectXi(player.name)}
                />
                <button
                  type="button"
                  aria-label="View stats"
                  aria-describedby={nameId}
                  onClick={() => setDetailsPlayer(player)}
                  className="card-focus focus-visible:relative focus-visible:z-10 inline-flex min-h-[44px] min-w-[44px] shrink-0 cursor-pointer items-center justify-center rounded-r-lg border-l border-slate-200 bg-slate-50 text-[#0D1B24] hover:bg-slate-200"
                >
                  <Info className="size-4" aria-hidden="true" />
                </button>
              </div>
            );
          })}

          {/* 12th slot: Impact player */}
          <div className="relative flex min-w-0 items-stretch rounded-lg border-2 border-dashed border-[#FFD166] bg-[#162C3B]">
            <button
              type="button"
              aria-pressed={selected === IMPACT_SLOT}
              aria-label={
                impactPlayer
                  ? `Impact player slot, ${impactPlayer}`
                  : "Impact player slot, empty"
              }
              onClick={handleSelectImpactSlot}
              onKeyDown={handleImpactSlotKeyDown}
              className={[
                "focus-visible:relative focus-visible:z-10 flex min-h-[76px] min-w-0 flex-1 cursor-pointer flex-col justify-between border-l-[6px] border-l-[#FFD166] px-2.5 py-2 text-left font-[family-name:var(--font-heading)] text-white",
                impactPlayer ? "rounded-l-md" : "rounded-md",
                selected === IMPACT_SLOT ? "bg-white/15" : "hover:bg-white/10",
              ].join(" ")}
            >
              <div className="w-full min-w-0">
                <span className="block text-[11px] font-bold text-[#FFD166]">
                  Impact player
                </span>
                <span className="line-clamp-2 break-words text-[14px] leading-snug font-extrabold text-white sm:text-[15px] sm:leading-tight">
                  {impactLastName ?? "Pick one"}
                </span>
              </div>
              <span className="text-[11px] font-medium text-white/80">
                {impactPlayer ? "Tap to change" : "From the bench"}
              </span>
            </button>
            {impactPlayer && (
              <button
                type="button"
                aria-label="Clear impact player"
                onClick={() => {
                  onSetImpact(null);
                  setAlertMessage(null);
                  setShakeTarget(null);
                  setSelected(null);
                  setStatusHint(`Cleared ${teamCode}'s impact player.`);
                }}
                className="focus-visible:relative focus-visible:z-10 inline-flex min-h-[44px] min-w-[44px] shrink-0 cursor-pointer items-center justify-center rounded-r-md border-l border-[#FFD166]/40 text-[#FFD166] hover:bg-white/10"
              >
                <X className="size-4" aria-hidden="true" />
              </button>
            )}
          </div>
        </div>
      </section>

      {/* Refusal alert (role="alert") & swap guidance */}
      <div className="my-3 flex flex-col gap-1.5">
        {alertMessage && (
          <p
            role="alert"
            className="rounded-lg border-l-4 border-[#DC2626] bg-[#FEE2E2] px-3 py-2 text-sm font-bold text-[#450A0A]"
          >
            {alertMessage}
          </p>
        )}
        <p className="text-sm text-white/90" role="status">
          {statusHint}
        </p>
      </div>

      {/* Bench */}
      <section aria-label={`${teamCode} Bench`}>
        <h3 className="mb-2 font-[family-name:var(--font-heading)] text-sm font-extrabold tracking-wide uppercase text-white/90">
          Bench ({benchPlayers.length})
        </h3>
        <div className="grid grid-cols-2 items-stretch gap-2 lg:grid-cols-3">
          {benchPlayers.map((player, idx) => {
            const nameId = `${baseId}-bench-${idx}`;
            const shakeMode =
              shakeTarget?.name === player.name
                ? shakeTarget.tick % 2 === 1
                  ? "a"
                  : "b"
                : false;
            return (
              <div
                key={player.name}
                data-player-tile={player.name}
                className="flex min-w-0 items-stretch rounded-lg bg-white shadow-sm"
              >
                <PlayerCard
                  player={player}
                  isImpact={impactPlayer === player.name}
                  recommended={recommendedImpact === player.name}
                  shake={shakeMode}
                  onShakeEnd={() =>
                    setShakeTarget((prev) =>
                      prev?.name === player.name ? null : prev,
                    )
                  }
                  nameId={nameId}
                  onSelect={() => handleSelectBench(player.name)}
                />
                <button
                  type="button"
                  aria-label="View stats"
                  aria-describedby={nameId}
                  onClick={() => setDetailsPlayer(player)}
                  className="card-focus focus-visible:relative focus-visible:z-10 inline-flex min-h-[44px] min-w-[44px] shrink-0 cursor-pointer items-center justify-center rounded-r-lg border-l border-slate-200 bg-slate-50 text-[#0D1B24] hover:bg-slate-200"
                >
                  <Info className="size-4" aria-hidden="true" />
                </button>
              </div>
            );
          })}
        </div>
      </section>

      <CardDetails
        player={detailsPlayer}
        open={detailsPlayer !== null}
        onOpenChange={(open) => {
          if (!open) setDetailsPlayer(null);
        }}
      />
    </div>
  );
}
