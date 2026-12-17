"use client";

import { useId, useState } from "react";
import { FIELD_SPOTS, XI_POS } from "./fieldSpots";
import type { VenueData } from "./venueData";

const TAU = Math.PI * 2;
const GENERIC_RX = 68;
const GENERIC_RY = 76;
const GENERIC_OUTER_RX = 92;
const GENERIC_OUTER_RY = 100;

function sampleRadius(arr: readonly number[], angle: number): number {
  const n = arr.length;
  const frac = ((((angle % TAU) + TAU) % TAU) / TAU) * n;
  const i = Math.floor(frac) % n;
  const t = frac - Math.floor(frac);
  return arr[i] * (1 - t) + arr[(i + 1) % n] * t;
}

function ellipseRadius(rx: number, ry: number, angle: number): number {
  return (rx * ry) / Math.hypot(ry * Math.cos(angle), rx * Math.sin(angle));
}

function radiiToPath(radii: readonly number[], inset = 0): string {
  const n = radii.length;
  if (n === 0) return "";
  const parts: string[] = [];
  for (let i = 0; i < n; i++) {
    const a = (i * TAU) / n;
    const r = Math.max(4, radii[i] - inset);
    const x = (Math.cos(a) * r).toFixed(2);
    const y = (Math.sin(a) * r).toFixed(2);
    parts.push(`${i === 0 ? "M" : "L"}${x},${y}`);
  }
  return `${parts.join(" ")} Z`;
}

export type Field2DProps = {
  venue: VenueData | null;
  fielders: string[];
  ballT: number;
  team1Code?: string;
  team2Code?: string;
  team1Color?: string;
  team1TextColor?: string;
  team2Color?: string;
  team2TextColor?: string;
  fieldingTeamCode?: string;
  fieldingColor?: string;
  fieldingTextColor?: string;
  venueLabel?: string;
};

export function Field2D({
  venue,
  fielders,
  ballT,
  team1Code,
  team2Code,
  team1Color = "#0A4DA2",
  team1TextColor = "#FFFFFF",
  team2Color = "#F9C80E",
  team2TextColor = "#111111",
  fieldingTeamCode,
  fieldingColor = "#FFFFFF",
  fieldingTextColor = "#111111",
  venueLabel,
}: Field2DProps) {
  const clipId = useId();
  const [selectedFielder, setSelectedFielder] = useState<string | null>(null);

  const clampedT = Number.isFinite(ballT)
    ? Math.max(0, Math.min(1, ballT))
    : 0.5;
  // 0 is team1's end (top, -10.5), 1 is team2's end (bottom, +10.5)
  const ballY = Number((-10.5 + clampedT * 21).toFixed(2));

  const maxR = venue
    ? Math.max(...venue.prof.outer, ...venue.prof.field, 100)
    : GENERIC_OUTER_RY;
  const pad = Math.ceil(maxR * 1.12);

  const rFieldAt = (a: number): number =>
    venue ? sampleRadius(venue.prof.field, a) : ellipseRadius(GENERIC_RX, GENERIC_RY, a);

  const outerPath = venue ? radiiToPath(venue.prof.outer) : null;
  const fieldPath = venue ? radiiToPath(venue.prof.field) : null;
  const ropePath = venue ? radiiToPath(venue.prof.field, 4.5) : null;

  const placedFielders = FIELD_SPOTS.map(([fx, fz], idx) => {
    const a = Math.atan2(fz, fx);
    const r = Math.hypot(fx, fz) * rFieldAt(a) * 0.86;
    const x = Math.cos(a) * r;
    const y = Math.sin(a) * r;
    const name = fielders[idx] ?? `Fielder ${idx + 1}`;
    const pos = XI_POS[idx] ?? "fielder";
    return { idx, x, y, name, pos };
  });

  const stripeCount = 14;
  const stripeHeight = (pad * 2) / stripeCount;

  const ariaLabel = venueLabel
    ? `${venueLabel} 2D cricket ground${fieldingTeamCode ? ` with ${fieldingTeamCode} fielding` : ""}`
    : "2D cricket ground";

  return (
    <div className="relative w-full overflow-hidden rounded-2xl bg-[#163623] shadow-inner">
      <svg
        viewBox={`${-pad} ${-pad} ${pad * 2} ${pad * 2}`}
        className="block aspect-square w-full max-h-[380px]"
        role="img"
        aria-label={ariaLabel}
      >
        <defs>
          <clipPath id={clipId}>
            {fieldPath ? (
              <path d={fieldPath} />
            ) : (
              <ellipse cx="0" cy="0" rx={GENERIC_RX} ry={GENERIC_RY} />
            )}
          </clipPath>
        </defs>

        {/* Stadium stands silhouette */}
        {outerPath ? (
          <path
            d={outerPath}
            fill="#C7C2B6"
            stroke="#8B867A"
            strokeWidth="2"
            data-outer-shape="venue"
          />
        ) : (
          <ellipse
            cx="0"
            cy="0"
            rx={GENERIC_OUTER_RX}
            ry={GENERIC_OUTER_RY}
            fill="#C7C2B6"
            stroke="#8B867A"
            strokeWidth="2"
            data-outer-shape="generic"
          />
        )}

        {/* Mowed outfield grass clipped to the ground outline */}
        <g clipPath={`url(#${clipId})`}>
          {Array.from({ length: stripeCount }, (_, i) => (
            <rect
              key={i}
              x={-pad}
              y={-pad + i * stripeHeight}
              width={pad * 2}
              height={stripeHeight + 0.5}
              fill={i % 2 === 0 ? "#2E6B3F" : "#367646"}
            />
          ))}
        </g>

        {/* Outfield outline */}
        {fieldPath ? (
          <path
            d={fieldPath}
            fill="none"
            stroke="#24313B"
            strokeWidth="2"
            data-shape="venue"
          />
        ) : (
          <ellipse
            cx="0"
            cy="0"
            rx={GENERIC_RX}
            ry={GENERIC_RY}
            fill="none"
            stroke="#24313B"
            strokeWidth="2"
            data-shape="generic"
          />
        )}

        {/* Boundary rope */}
        {ropePath ? (
          <path
            d={ropePath}
            fill="none"
            stroke="#F6F5EE"
            strokeWidth="1.4"
          />
        ) : (
          <ellipse
            cx="0"
            cy="0"
            rx={GENERIC_RX - 4.5}
            ry={GENERIC_RY - 4.5}
            fill="none"
            stroke="#F6F5EE"
            strokeWidth="1.4"
          />
        )}

        {/* 30-yard inner circle */}
        <ellipse
          cx="0"
          cy="0"
          rx="27.5"
          ry="37.5"
          fill="none"
          stroke="#E9F1E6"
          strokeOpacity="0.65"
          strokeWidth="1.1"
          strokeDasharray="4 4"
        />

        {/* Pitch square and strip */}
        <rect
          x="-5.5"
          y="-13"
          width="11"
          height="26"
          rx="1"
          fill="#BFA574"
        />
        <rect
          x="-3.2"
          y="-11"
          width="6.4"
          height="22"
          rx="0.5"
          fill="#D9C291"
        />
        {/* Popping creases */}
        <line x1="-4.5" y1="-8.84" x2="4.5" y2="-8.84" stroke="#FFFFFF" strokeWidth="0.9" />
        <line x1="-4.5" y1="8.84" x2="4.5" y2="8.84" stroke="#FFFFFF" strokeWidth="0.9" />
        {/* Stumps */}
        <line x1="-1.4" y1="-10.2" x2="1.4" y2="-10.2" stroke="#FFFFFF" strokeWidth="1.4" />
        <line x1="-1.4" y1="10.2" x2="1.4" y2="10.2" stroke="#FFFFFF" strokeWidth="1.4" />

        {/* Team end badges (Team 1 at top / ballT=0, Team 2 at bottom / ballT=1) */}
        {team1Code && (
          <g transform="translate(0, -22)">
            <rect
              x="-14"
              y="-6.5"
              width="28"
              height="13"
              rx="6.5"
              fill={team1Color}
              stroke="#FFFFFF"
              strokeWidth="0.8"
            />
            <text
              x="0"
              y="0.5"
              textAnchor="middle"
              dominantBaseline="middle"
              fill={team1TextColor}
              fontSize="7.5"
              fontWeight="700"
            >
              {team1Code}
            </text>
          </g>
        )}
        {team2Code && (
          <g transform="translate(0, 22)">
            <rect
              x="-14"
              y="-6.5"
              width="28"
              height="13"
              rx="6.5"
              fill={team2Color}
              stroke="#FFFFFF"
              strokeWidth="0.8"
            />
            <text
              x="0"
              y="0.5"
              textAnchor="middle"
              dominantBaseline="middle"
              fill={team2TextColor}
              fontSize="7.5"
              fontWeight="700"
            >
              {team2Code}
            </text>
          </g>
        )}

        {/* 11 fielders in FIELD_SPOTS positions */}
        {placedFielders.map(({ idx, x, y, name, pos }) => (
          <g
            key={`${idx}-${name}`}
            transform={`translate(${x.toFixed(2)}, ${y.toFixed(2)})`}
            data-fielder={name}
            data-pos={pos}
            onClick={() => setSelectedFielder(`${name}, ${pos}`)}
            className="cursor-pointer"
          >
            <title>{`${name} — ${pos}`}</title>
            <circle
              r="4.2"
              fill={fieldingColor}
              stroke={fieldingTextColor}
              strokeWidth="1.1"
            />
            <circle r="1.4" fill={fieldingTextColor} opacity="0.65" />
          </g>
        ))}

        {/* Match probability ball along the pitch */}
        <g
          data-testid="field-ball"
          data-ball-t={clampedT}
          data-ball-y={ballY}
          className="ball-smooth"
          style={{ transform: `translate(0px, ${ballY}px)` }}
        >
          <circle
            cx="0"
            cy="0"
            r="3.8"
            fill="#C8102E"
            stroke="#FFFFFF"
            strokeWidth="1.1"
          />
          <line
            x1="-2.4"
            y1="-0.8"
            x2="2.4"
            y2="0.8"
            stroke="#F6F5EE"
            strokeWidth="0.7"
          />
        </g>
      </svg>

      {/* OSM attribution credit (required visible on the field) */}
      <span className="pointer-events-none absolute bottom-2 left-2 rounded bg-white/90 px-2 py-0.5 text-[11px] font-bold text-[#1A2230]">
        © OpenStreetMap contributors
      </span>

      {/* Optional tapped fielder readout */}
      {selectedFielder && (
        <span
          className="absolute right-2 bottom-2 rounded-full bg-[#0F2318]/90 px-2.5 py-0.5 text-xs font-bold text-white"
          role="status"
        >
          {selectedFielder}
        </span>
      )}
    </div>
  );
}
