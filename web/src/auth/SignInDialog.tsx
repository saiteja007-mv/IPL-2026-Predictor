"use client";

import { useId, useState, type FormEvent } from "react";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { isSupabaseConfigured } from "@/lib/supabase";
import { NOT_SET_UP, useSession } from "./useSession";

const FIELD =
  "light-surface-focus min-h-[44px] w-full rounded-lg border border-input bg-background px-3 text-base";
const BTN = "light-surface-focus h-11 min-h-[44px] cursor-pointer px-4 text-sm font-bold";

export function SignInDialog() {
  const { dialog, closeSignIn } = useSession();
  return (
    <Dialog open={dialog.open} onOpenChange={(open) => !open && closeSignIn()}>
      <DialogContent showCloseButton={false}>
        {isSupabaseConfigured() ? <SignInForm /> : <NotSetUp />}
      </DialogContent>
    </Dialog>
  );
}

function NotSetUp() {
  const { closeSignIn } = useSession();
  return (
    <>
      <DialogHeader>
        <DialogTitle>Sign in</DialogTitle>
        <DialogDescription>{NOT_SET_UP}</DialogDescription>
      </DialogHeader>
      <Button variant="outline" className={BTN} onClick={closeSignIn}>
        Close
      </Button>
    </>
  );
}

function SignInForm() {
  const { dialog, closeSignIn, signIn, signUp } = useSession();
  const id = useId();
  const [mode, setMode] = useState<"in" | "up">("in");
  const [error, setError] = useState<string | null>(null);
  const [info, setInfo] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirm, setConfirm] = useState("");
  const [name, setName] = useState("");

  function switchMode(next: "in" | "up") {
    setMode(next);
    setError(null);
    setInfo(null);
  }

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    setError(null);
    setInfo(null);
    if (mode === "in") {
      if (!email || !password) return setError("Enter your email and password.");
    } else {
      if (!name || !email || !password) return setError("Fill in all fields.");
      if (password !== confirm) return setError("Passwords do not match.");
      if (password.length < 6)
        return setError("Password must be at least 6 characters.");
    }
    setBusy(true);
    const res =
      mode === "in"
        ? await signIn(email, password)
        : await signUp(email, password, name);
    setBusy(false);
    if (!res.ok) setError(res.message ?? "Something went wrong. Try again.");
    else if (res.message) setInfo(res.message);
  }

  return (
    <>
      <DialogHeader>
        <DialogTitle>{mode === "in" ? "Sign in" : "Create account"}</DialogTitle>
        <DialogDescription>
          {dialog.message ?? "Sign in to save and load your predictions."}
        </DialogDescription>
      </DialogHeader>

      <div className="flex gap-2">
        <Button
          type="button"
          variant={mode === "in" ? "default" : "outline"}
          aria-pressed={mode === "in"}
          className={BTN}
          onClick={() => switchMode("in")}
        >
          Sign in
        </Button>
        <Button
          type="button"
          variant={mode === "up" ? "default" : "outline"}
          aria-pressed={mode === "up"}
          className={BTN}
          onClick={() => switchMode("up")}
        >
          Create account
        </Button>
      </div>

      <form onSubmit={onSubmit} noValidate className="flex flex-col gap-3">
        {mode === "up" && (
          <div className="flex flex-col gap-1">
            <label htmlFor={`${id}-name`} className="font-bold">
              Display name
            </label>
            <input
              id={`${id}-name`}
              className={FIELD}
              autoComplete="nickname"
              value={name}
              onChange={(e) => setName(e.target.value)}
            />
          </div>
        )}
        <div className="flex flex-col gap-1">
          <label htmlFor={`${id}-email`} className="font-bold">
            Email
          </label>
          <input
            id={`${id}-email`}
            type="email"
            className={FIELD}
            autoComplete="email"
            value={email}
            onChange={(e) => setEmail(e.target.value)}
          />
        </div>
        <div className="flex flex-col gap-1">
          <label htmlFor={`${id}-password`} className="font-bold">
            Password
          </label>
          <input
            id={`${id}-password`}
            type="password"
            className={FIELD}
            autoComplete={mode === "in" ? "current-password" : "new-password"}
            value={password}
            onChange={(e) => setPassword(e.target.value)}
          />
        </div>
        {mode === "up" && (
          <div className="flex flex-col gap-1">
            <label htmlFor={`${id}-confirm`} className="font-bold">
              Confirm password
            </label>
            <input
              id={`${id}-confirm`}
              type="password"
              className={FIELD}
              autoComplete="new-password"
              value={confirm}
              onChange={(e) => setConfirm(e.target.value)}
            />
          </div>
        )}

        <div aria-live="polite">
          {error && (
            <p role="alert" className="font-bold text-destructive">
              {error}
            </p>
          )}
          {info && <p role="status">{info}</p>}
        </div>

        <div className="flex flex-wrap gap-2">
          <Button type="submit" disabled={busy} className={BTN}>
            {busy ? "Please wait…" : mode === "in" ? "Sign in" : "Create account"}
          </Button>
          <Button type="button" variant="outline" className={BTN} onClick={closeSignIn}>
            Cancel
          </Button>
        </div>
      </form>
    </>
  );
}
