export class ApiError extends Error {
  status: number;
  detail: unknown;

  constructor(status: number, detail: unknown) {
    super(typeof detail === "string" ? detail : `API error ${status}`);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

function baseUrl(): string {
  return (process.env.NEXT_PUBLIC_API_URL ?? "").replace(/\/$/, "");
}

async function send(
  path: string,
  init: RequestInit,
  token?: string,
  accept = "application/json",
): Promise<Response> {
  const headers = new Headers(init.headers);
  headers.set("Accept", accept);
  if (token) headers.set("Authorization", `Bearer ${token}`);

  const res = await fetch(`${baseUrl()}${path}`, { ...init, headers });
  if (!res.ok) {
    let detail: unknown = res.statusText;
    try {
      const data = await res.json();
      if (data && typeof data === "object" && "detail" in data) {
        detail = (data as { detail: unknown }).detail;
      }
    } catch {
      // body was not JSON: keep the status text
    }
    throw new ApiError(res.status, detail);
  }
  return res;
}

async function request<T>(
  path: string,
  init: RequestInit,
  token?: string,
): Promise<T> {
  const res = await send(path, init, token);
  if (res.status === 204) return undefined as T;
  return (await res.json()) as T;
}

export function apiGet<T>(path: string, opts?: { token?: string }): Promise<T> {
  return request<T>(path, { method: "GET" }, opts?.token);
}

export function apiDelete(path: string, opts: { token: string }): Promise<void> {
  return request<void>(path, { method: "DELETE" }, opts.token);
}

/** Fetch a file (e.g. the xlsx export). Throws ApiError like the JSON calls. */
export async function apiDownload(
  path: string,
  opts: { token: string },
): Promise<Blob> {
  const res = await send(path, { method: "GET" }, opts.token, "*/*");
  return res.blob();
}

export function apiPost<T>(
  path: string,
  body: unknown,
  opts?: { token?: string; signal?: AbortSignal },
): Promise<T> {
  return request<T>(
    path,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal: opts?.signal,
    },
    opts?.token,
  );
}
