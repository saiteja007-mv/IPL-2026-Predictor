"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { useSession } from "@/auth/useSession";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { apiDelete, apiDownload, apiGet } from "@/lib/api";

type HistoryRow = {
  id: string | number;
  created_at?: string;
  team1: string;
  team2: string;
  venue: string;
  t1_prob: number;
  t2_prob: number;
  predicted_winner: string;
  outcome: { winner: string; correct: boolean } | null;
};

const REVOKE_DELAY_MS = 250;

// Buttons on the dark page: explicit colours and the light focus ring.
const PAGE_BTN =
  "card-focus inline-flex min-h-[44px] cursor-pointer items-center justify-center rounded-xl px-4 text-sm font-extrabold disabled:cursor-default disabled:opacity-60";
const PRIMARY = `${PAGE_BTN} bg-[#D3BC8A] text-[#111111] hover:bg-[#e1cfa6]`;
const SECONDARY = `${PAGE_BTN} border-2 border-white bg-transparent text-white hover:bg-white/15`;
// Buttons inside the white dialog: dark focus ring.
const BTN = "light-surface-focus h-11 min-h-[44px] cursor-pointer px-4 text-sm font-bold";

function outcomeText(o: HistoryRow["outcome"]): string {
  if (o === null) return "Not played yet";
  return o.correct ? "Called it" : "Missed";
}

function chance(r: HistoryRow): string {
  const p = r.predicted_winner === r.team1 ? r.t1_prob : r.t2_prob;
  return `${r.predicted_winner} ${Math.round(p * 100)}%`;
}

export default function HistoryPage() {
  const { session, ready, openSignIn } = useSession();
  return (
    <section className="flex flex-col gap-4">
      <h1 className="text-2xl font-extrabold">History</h1>
      {!ready ? (
        <p role="status">Loading…</p>
      ) : !session ? (
        <div className="flex flex-col items-start gap-3">
          <p>Sign in to see your saved predictions.</p>
          <button
            type="button"
            className={PRIMARY}
            onClick={() => openSignIn("Sign in to see your history.")}
          >
            Sign in
          </button>
        </div>
      ) : (
        // keyed by user so another account never sees the previous rows
        <HistoryList key={session.email} token={session.token} />
      )}
    </section>
  );
}

function HistoryList({ token }: { token: string }) {
  const { describeError } = useSession();
  const [rows, setRows] = useState<HistoryRow[] | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const [toDelete, setToDelete] = useState<HistoryRow | null>(null);
  const [busy, setBusy] = useState(false);
  const [exporting, setExporting] = useState(false);
  const exportingRef = useRef(false);

  const fail = useCallback(
    (e: unknown) => setMessage(describeError(e)),
    [describeError],
  );

  useEffect(() => {
    let cancelled = false;
    apiGet<HistoryRow[]>("/history", { token })
      .then((r) => {
        if (cancelled) return;
        setRows(r);
        setMessage(null);
      })
      .catch((e: unknown) => {
        if (!cancelled) fail(e);
      });
    return () => {
      cancelled = true;
    };
  }, [token, fail]);

  async function confirmDelete() {
    if (!toDelete) return;
    setBusy(true);
    try {
      await apiDelete(`/history/${toDelete.id}`, { token });
      setRows((rs) => rs?.filter((r) => r.id !== toDelete.id) ?? rs);
      setMessage(null);
    } catch (e) {
      fail(e);
    } finally {
      setBusy(false);
      setToDelete(null);
    }
  }

  async function exportXlsx() {
    if (exportingRef.current) return; // a second click while the first is in flight
    exportingRef.current = true;
    setExporting(true);
    try {
      const blob = await apiDownload("/history/export.xlsx", { token });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "ipl-predictions.xlsx";
      a.click();
      // Some browsers start the download after click() returns; revoking at once can cancel it.
      setTimeout(() => URL.revokeObjectURL(url), REVOKE_DELAY_MS);
    } catch (e) {
      fail(e);
    } finally {
      exportingRef.current = false;
      setExporting(false);
    }
  }

  return (
    <>
      <div className="flex flex-wrap items-center gap-3">
        <button
          type="button"
          className={PRIMARY}
          onClick={exportXlsx}
          disabled={!rows?.length || exporting}
        >
          Export to Excel
        </button>
        <p role="status" className="font-bold">
          {message}
        </p>
      </div>

      {rows === null ? (
        !message && <p role="status">Loading your predictions…</p>
      ) : rows.length === 0 ? (
        <p>No saved predictions yet. Save one from the Match screen.</p>
      ) : (
        <ul className="flex flex-col gap-3">
          {rows.map((r) => (
            <li
              key={r.id}
              className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-current/30 p-3"
            >
              <div className="flex flex-col gap-1">
                <p className="font-extrabold">
                  {r.team1} vs {r.team2}
                </p>
                <p className="text-sm">{r.venue}</p>
                <p className="text-sm">
                  Chance: {chance(r)} &middot; <strong>{outcomeText(r.outcome)}</strong>
                </p>
              </div>
              <button
                type="button"
                className={SECONDARY}
                onClick={() => setToDelete(r)}
                aria-label={`Delete ${r.team1} vs ${r.team2} prediction`}
              >
                Delete
              </button>
            </li>
          ))}
        </ul>
      )}

      <Dialog open={toDelete !== null} onOpenChange={(o) => !o && setToDelete(null)}>
        <DialogContent showCloseButton={false}>
          <DialogHeader>
            <DialogTitle>Delete this prediction?</DialogTitle>
            <DialogDescription>
              {toDelete && `${toDelete.team1} vs ${toDelete.team2}. `}
              This is permanent and cannot be undone.
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button variant="outline" className={BTN} onClick={() => setToDelete(null)}>
              Cancel
            </Button>
            <Button
              variant="destructive"
              className={BTN}
              disabled={busy}
              onClick={confirmDelete}
            >
              Delete
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </>
  );
}
