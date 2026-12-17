"use client";

import {
  useCallback,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from "react";
import type { Session as SupabaseSession } from "@supabase/supabase-js";
import { ApiError } from "@/lib/api";
import { getSupabase, isSupabaseConfigured } from "@/lib/supabase";
import { SignInDialog } from "./SignInDialog";
import {
  CHECK_EMAIL,
  GENERIC_ERROR,
  HISTORY_UNAVAILABLE,
  NOT_SET_UP,
  SESSION_EXPIRED,
  SIGN_IN_TO_SAVE,
  SessionContext,
  isUnavailable,
  type AuthResult,
  type Session,
  type SessionValue,
} from "./useSession";

function toSession(s: SupabaseSession | null): Session | null {
  if (!s) return null;
  const email = s.user.email ?? "";
  const name = s.user.user_metadata?.display_name;
  return {
    token: s.access_token,
    email,
    name: typeof name === "string" && name ? name : email,
  };
}

function reason(e: unknown): string {
  return e instanceof Error ? e.message : "unknown error";
}

/** One shared session for the whole app, plus the sign-in dialog. */
export function AuthProvider({ children }: { children: ReactNode }) {
  const [session, setSession] = useState<Session | null>(null);
  // Unconfigured means nothing to wait for.
  const [ready, setReady] = useState(() => !isSupabaseConfigured());
  const [dialog, setDialog] = useState<{ open: boolean; message?: string }>({
    open: false,
  });

  useEffect(() => {
    const sb = getSupabase();
    if (!sb) return;
    let cancelled = false;
    sb.auth
      .getSession()
      .then(({ data }) => {
        if (!cancelled) setSession(toSession(data.session));
      })
      .catch(() => {
        // treat an unreadable stored session as a guest
      })
      .finally(() => {
        if (!cancelled) setReady(true);
      });
    const { data } = sb.auth.onAuthStateChange((_event, s) => {
      setSession(toSession(s));
    });
    return () => {
      cancelled = true;
      data.subscription.unsubscribe();
    };
  }, []);

  const openSignIn = useCallback(
    (message?: string) => setDialog({ open: true, message }),
    [],
  );
  const closeSignIn = useCallback(() => setDialog({ open: false }), []);

  const signIn = useCallback(
    async (email: string, password: string): Promise<AuthResult> => {
      const sb = getSupabase();
      if (!sb) return { ok: false, message: NOT_SET_UP };
      try {
        const { error } = await sb.auth.signInWithPassword({ email, password });
        if (error) return { ok: false, message: `Sign-in failed: ${error.message}` };
        setDialog({ open: false });
        return { ok: true };
      } catch (e) {
        return { ok: false, message: `Sign-in failed: ${reason(e)}` };
      }
    },
    [],
  );

  const signUp = useCallback(
    async (email: string, password: string, name: string): Promise<AuthResult> => {
      const sb = getSupabase();
      if (!sb) return { ok: false, message: NOT_SET_UP };
      if (password.length < 6)
        return { ok: false, message: "Password must be at least 6 characters." };
      try {
        const { data, error } = await sb.auth.signUp({
          email,
          password,
          options: { data: { display_name: name } },
        });
        if (error) return { ok: false, message: `Sign-up failed: ${error.message}` };
        if (data.session && data.user) {
          // Same as the old app: keep the chosen display name on the profile row.
          await sb
            .from("user_profiles")
            .upsert({ id: data.user.id, display_name: name });
          setDialog({ open: false });
          return { ok: true };
        }
        return { ok: true, message: CHECK_EMAIL };
      } catch (e) {
        return { ok: false, message: `Sign-up failed: ${reason(e)}` };
      }
    },
    [],
  );

  const signOut = useCallback(async () => {
    setSession(null);
    try {
      await getSupabase()?.auth.signOut();
    } catch {
      // the local session is already cleared
    }
  }, []);

  const on401 = useCallback(
    (detail: unknown) => {
      if (detail === "session_expired") {
        void signOut();
        setDialog({ open: true, message: SESSION_EXPIRED });
      } else {
        setDialog({ open: true, message: SIGN_IN_TO_SAVE });
      }
    },
    [signOut],
  );

  const describeError = useCallback(
    (err: unknown): string | null => {
      if (err instanceof ApiError && err.status === 401) {
        on401(err.detail);
        return null;
      }
      return isUnavailable(err) ? HISTORY_UNAVAILABLE : GENERIC_ERROR;
    },
    [on401],
  );

  const value = useMemo<SessionValue>(
    () => ({
      session,
      ready,
      signIn,
      signUp,
      signOut,
      openSignIn,
      closeSignIn,
      dialog,
      on401,
      describeError,
    }),
    [session, ready, signIn, signUp, signOut, openSignIn, closeSignIn, dialog, on401, describeError],
  );

  return (
    <SessionContext.Provider value={value}>
      {children}
      <SignInDialog />
    </SessionContext.Provider>
  );
}
