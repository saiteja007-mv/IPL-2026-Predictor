"use client";

import { createContext, useContext } from "react";
import { ApiError } from "@/lib/api";

export const SESSION_EXPIRED = "Your session expired. Sign in again.";
export const SIGN_IN_TO_SAVE = "Sign in to save predictions.";
export const NOT_SET_UP = "Sign-in is not set up yet.";
export const HISTORY_UNAVAILABLE =
  "History is unavailable right now. Try again later.";
export const GENERIC_ERROR = "Something went wrong. Try again.";
export const CHECK_EMAIL =
  "Account created. Check your email to confirm, then sign in.";

export type Session = { token: string; email: string; name: string };
export type AuthResult = { ok: boolean; message?: string };

export type SessionValue = {
  /** null for a guest */
  session: Session | null;
  /** false until the stored session has been read */
  ready: boolean;
  signIn: (email: string, password: string) => Promise<AuthResult>;
  signUp: (email: string, password: string, name: string) => Promise<AuthResult>;
  signOut: () => Promise<void>;
  openSignIn: (message?: string) => void;
  closeSignIn: () => void;
  dialog: { open: boolean; message?: string };
  /** The one place a 401 is handled: sign-in prompt, plus sign-out if expired. */
  on401: (detail: unknown) => void;
  /**
   * Handle a failed authenticated call. 401s go to on401 and return null (the
   * dialog explains); anything else returns a plain message for the page.
   */
  describeError: (err: unknown) => string | null;
};

export const GUEST_VALUE: SessionValue = {
  session: null,
  ready: true,
  signIn: async () => ({ ok: false, message: NOT_SET_UP }),
  signUp: async () => ({ ok: false, message: NOT_SET_UP }),
  signOut: async () => {},
  openSignIn: () => {},
  closeSignIn: () => {},
  dialog: { open: false },
  on401: () => {},
  describeError: () => GENERIC_ERROR,
};

export const SessionContext = createContext<SessionValue>(GUEST_VALUE);

export function useSession(): SessionValue {
  return useContext(SessionContext);
}

export function isUnavailable(err: unknown): boolean {
  return err instanceof ApiError && (err.status === 502 || err.status === 503);
}
