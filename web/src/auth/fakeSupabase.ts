import { vi } from "vitest";

export type FakeUser = { email: string; name?: string };

/** In-memory stand-in for the Supabase client. No real project URL or key. */
export function fakeSupabase(user: FakeUser | null = null) {
  type Listener = (event: string, session: unknown) => void;
  const listeners = new Set<Listener>();
  const toSession = (u: FakeUser | null) =>
    u
      ? {
          access_token: "tok",
          user: {
            id: "u1",
            email: u.email,
            user_metadata: u.name ? { display_name: u.name } : {},
          },
        }
      : null;
  let current = toSession(user);
  const emit = (event: string, session: unknown) => {
    current = session as typeof current;
    listeners.forEach((l) => l(event, session));
  };

  const upsert = vi.fn().mockResolvedValue({ error: null });
  const auth = {
    getSession: vi.fn(async () => ({ data: { session: current } })),
    onAuthStateChange: vi.fn((cb: Listener) => {
      listeners.add(cb);
      return { data: { subscription: { unsubscribe: () => listeners.delete(cb) } } };
    }),
    signInWithPassword: vi.fn(async ({ email }: { email: string }) => {
      const session = toSession({ email });
      emit("SIGNED_IN", session);
      return { data: { session }, error: null };
    }),
    signUp: vi.fn(
      async (): Promise<{
        data: { session: unknown; user: { id: string } };
        error: null;
      }> => ({ data: { session: null, user: { id: "u2" } }, error: null }),
    ),
    signOut: vi.fn(async () => {
      emit("SIGNED_OUT", null);
      return { error: null };
    }),
  };
  const client = { auth, from: vi.fn(() => ({ upsert })) };
  return { client, auth, upsert, emit };
}
