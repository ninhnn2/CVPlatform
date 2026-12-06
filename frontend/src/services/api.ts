/** Thin fetch wrapper: JSON in/out, and server errors turned into readable messages. */
export class ApiError extends Error {
  constructor(message: string, public status: number, public errors: string[] = []) { super(message); }
}

function describe(detail: unknown): { message: string; errors: string[] } {
  if (typeof detail === "string") return { message: detail, errors: [] };
  if (Array.isArray(detail)) {  // FastAPI / Pydantic validation errors
    const errors = detail.map((d: any) => `${(d.loc ?? []).filter((p: any) => p !== "body").join(".")}: ${d.msg}`);
    return { message: errors.join("; "), errors };
  }
  if (detail && typeof detail === "object") {
    const d = detail as any;
    return { message: d.message ?? "request failed", errors: d.errors ?? [] };
  }
  return { message: "request failed", errors: [] };
}

export async function api<T = any>(path: string, init?: RequestInit & { json?: unknown }): Promise<T> {
  const opts: RequestInit = { ...init };
  if (init?.json !== undefined) {
    opts.body = JSON.stringify(init.json);
    opts.headers = { "Content-Type": "application/json", ...(init.headers ?? {}) };
    opts.method = init.method ?? "POST";
  }
  let res: Response;
  try {
    res = await fetch(path, opts);
  } catch {
    throw new ApiError("Cannot reach the API server", 0);
  }
  if (res.status === 204) return undefined as T;
  const body = await res.json().catch(() => null);
  if (!res.ok) {
    const { message, errors } = describe(body?.detail);
    throw new ApiError(message || res.statusText, res.status, errors);
  }
  return body as T;
}

export function wsUrl(path: string): string {
  return `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}${path}`;
}

export const fmt = {
  int: (n?: number | null) => (n == null ? "–" : n.toLocaleString("en-US")),
  pct: (n?: number | null, d = 1) => (n == null ? "–" : `${(n * 100).toFixed(d)}%`),
  num: (n?: number | null, d = 4) => (n == null ? "–" : n.toFixed(d)),
  bytes: (n?: number | null) => {
    if (n == null) return "–";
    const units = ["B", "KB", "MB", "GB", "TB"];
    let i = 0, v = n;
    while (v >= 1024 && i < units.length - 1) { v /= 1024; i++; }
    return `${v.toFixed(v >= 100 || i === 0 ? 0 : 1)} ${units[i]}`;
  },
  big: (n?: number | null) => {
    if (n == null) return "–";
    if (n >= 1e9) return `${(n / 1e9).toFixed(2)} G`;
    if (n >= 1e6) return `${(n / 1e6).toFixed(2)} M`;
    if (n >= 1e3) return `${(n / 1e3).toFixed(1)} K`;
    return String(n);
  },
  duration: (s?: number | null) => {
    if (s == null) return "–";
    if (s < 60) return `${s.toFixed(0)} s`;
    const m = Math.floor(s / 60);
    return m < 60 ? `${m} min ${Math.round(s % 60)} s` : `${Math.floor(m / 60)} h ${m % 60} min`;
  },
  date: (iso?: string | null) => (iso ? new Date(iso).toLocaleString() : "–"),
};
