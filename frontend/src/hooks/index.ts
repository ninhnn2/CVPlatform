import { useCallback, useEffect, useRef, useState } from "react";
import { api, wsUrl } from "../services/api";
import type { JobEvent, Resources } from "../types";

/** GET with optional polling. `path = null` disables the request. */
export function useApi<T>(path: string | null, pollMs = 0) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(path !== null);
  const reload = useCallback(async () => {
    if (path === null) return;
    try {
      setData(await api<T>(path));
      setError(null);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }, [path]);
  useEffect(() => {
    setLoading(path !== null);
    if (path === null) { setData(null); return; }
    reload();
    if (!pollMs) return;
    const t = setInterval(reload, pollMs);
    return () => clearInterval(t);
  }, [path, pollMs, reload]);
  return { data, error, loading, reload };
}

/** Reconnecting WebSocket that hands every JSON message to `onMessage`. */
function useSocket(path: string | null, onMessage: (msg: any) => void, onOpen?: () => void) {
  const [connected, setConnected] = useState(false);
  const handler = useRef(onMessage);
  handler.current = onMessage;
  const opened = useRef(onOpen);
  opened.current = onOpen;
  useEffect(() => {
    if (!path) return;
    let ws: WebSocket | null = null;
    let closed = false;
    let retry: ReturnType<typeof setTimeout>;
    const connect = () => {
      ws = new WebSocket(wsUrl(path));
      ws.onopen = () => { setConnected(true); opened.current?.(); };
      ws.onmessage = (ev) => handler.current(JSON.parse(ev.data));
      ws.onclose = () => { setConnected(false); if (!closed) retry = setTimeout(connect, 2000); };
    };
    connect();
    return () => { closed = true; clearTimeout(retry); ws?.close(); };
  }, [path]);
  return connected;
}

/** Live host metrics, plus a short history for sparklines. */
export function useSystem(historyLength = 60) {
  const [current, setCurrent] = useState<Resources | null>(null);
  const [history, setHistory] = useState<{ t: number; gpu: number; gpuMem: number; cpu: number }[]>([]);
  const connected = useSocket("/ws/system", (r: Resources) => {
    setCurrent(r);
    const g = r.gpu.gpus[0];
    setHistory((h) => [...h.slice(-(historyLength - 1)), {
      t: Date.now(), gpu: g?.utilization ?? 0, gpuMem: g ? (g.memory_used_mb / g.memory_total_mb) * 100 : 0, cpu: r.cpu_percent,
    }]);
  });
  return { current, history, connected };
}

/** A job's event stream. The server replays from the start on every (re)connect, so the list is reset then. */
export function useJobEvents(jobId: string | undefined) {
  const [events, setEvents] = useState<JobEvent[]>([]);
  const connected = useSocket(jobId ? `/ws/jobs/${jobId}` : null,
    (msg: { events: JobEvent[] }) => setEvents((prev) => [...prev, ...msg.events]),
    () => setEvents([]));
  return { events, connected };
}
