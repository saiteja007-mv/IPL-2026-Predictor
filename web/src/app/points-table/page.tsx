"use client";

import { useEffect, useState } from "react";
import { apiGet } from "@/lib/api";

type Row = {
  Team: string;
  M: number;
  W: number;
  L: number;
  NR: number;
  Pts: number;
  NRR: number;
};
type PointsOut = { season: number; rows: Row[] };

const QUALIFY_PLACES = 4;

export default function PointsTablePage() {
  const [data, setData] = useState<PointsOut | null>(null);
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    let cancelled = false;
    apiGet<PointsOut>("/points-table")
      .then((d) => !cancelled && setData(d))
      .catch(() => !cancelled && setFailed(true));
    return () => {
      cancelled = true;
    };
  }, [attempt]);

  return (
    <section className="flex flex-col gap-4">
      <h1 className="text-2xl font-extrabold">Points table</h1>

      {failed ? (
        <div className="flex flex-col items-start gap-3">
          <p role="alert" className="font-bold">
            Couldn&apos;t load the points table. Try again.
          </p>
          <button
            type="button"
            className="card-focus min-h-[44px] cursor-pointer rounded-xl bg-[#D3BC8A] px-5 text-sm font-extrabold text-[#111111]"
            onClick={() => {
              setFailed(false);
              setAttempt((n) => n + 1);
            }}
          >
            Try again
          </button>
        </div>
      ) : !data ? (
        <p role="status">Loading the points table…</p>
      ) : data.rows.length === 0 ? (
        <p>No matches have been played yet.</p>
      ) : (
        <>
          <div className="overflow-x-auto">
            <table className="w-full min-w-[28rem] border-collapse text-left tabular-nums">
              <caption className="pb-2 text-left font-bold">
                IPL {data.season} points table
              </caption>
              <thead>
                <tr className="border-b-2 border-current">
                  <th scope="col" className="p-2">Pos</th>
                  <th scope="col" className="p-2">Team</th>
                  <th scope="col" className="p-2 text-right">M</th>
                  <th scope="col" className="p-2 text-right">W</th>
                  <th scope="col" className="p-2 text-right">L</th>
                  <th scope="col" className="p-2 text-right">NR</th>
                  <th scope="col" className="p-2 text-right">Pts</th>
                  <th scope="col" className="p-2 text-right">NRR</th>
                </tr>
              </thead>
              <tbody>
                {data.rows.map((r, i) => (
                  <tr key={r.Team} className="border-b border-current/30">
                    <td className="p-2">{i + 1}</td>
                    <th scope="row" className="p-2">
                      {r.Team}
                      {i < QUALIFY_PLACES && (
                        <span
                          role="img"
                          aria-label="Qualified"
                          className="ml-2 rounded border border-current px-1.5 text-xs font-extrabold"
                        >
                          Q
                        </span>
                      )}
                    </th>
                    <td className="p-2 text-right">{r.M}</td>
                    <td className="p-2 text-right">{r.W}</td>
                    <td className="p-2 text-right">{r.L}</td>
                    <td className="p-2 text-right">{r.NR}</td>
                    <td className="p-2 text-right font-bold">{r.Pts}</td>
                    <td className="p-2 text-right">
                      {r.NRR > 0 ? "+" : ""}
                      {r.NRR.toFixed(3)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="text-sm">Q: Qualified (top four).</p>
        </>
      )}
    </section>
  );
}
