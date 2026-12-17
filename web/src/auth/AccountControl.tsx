"use client";

import { useSession } from "./useSession";

const BTN =
  "card-focus inline-flex min-h-[44px] min-w-[44px] cursor-pointer items-center justify-center rounded-lg px-4 text-sm font-bold text-[var(--on-page)] hover:bg-white/15";

/** Sign in, or who is signed in plus Sign out. Lives in the header. */
export function AccountControl() {
  const { session, ready, openSignIn, signOut } = useSession();
  if (!ready) return null;
  if (!session) {
    return (
      <button type="button" className={BTN} onClick={() => openSignIn()}>
        Sign in
      </button>
    );
  }
  return (
    <div className="flex flex-wrap items-center gap-2 text-sm text-[var(--on-page)]">
      <span>
        Signed in as <strong>{session.name}</strong>
      </span>
      <button type="button" className={BTN} onClick={() => void signOut()}>
        Sign out
      </button>
    </div>
  );
}
