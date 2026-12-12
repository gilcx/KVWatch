import { useEffect, useState } from "react";
import type { Status, Point } from "./model";

export function useTelemetry(rank: string) {
  const [status, setStatus] = useState<Status>();
  const [history, setHistory] = useState<Point[]>([]);
  const [error, setError] = useState("");
  useEffect(() => {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function read(path: string) {
      const r = await fetch(path, {
        signal: controller.signal,
        cache: "no-store",
      });
      if (!r.ok) throw Error("Dashboard returned HTTP " + r.status);
      return r.json();
    }
    async function poll() {
      try {
        const [s, h] = await Promise.all([
          read("/api/status"),
          read("/api/history?engine=" + encodeURIComponent(rank)),
        ]);
        if (!controller.signal.aborted) {
          setStatus(s);
          setHistory(h);
          setError("");
        }
      } catch (e) {
        if (!controller.signal.aborted) setError(String(e));
      } finally {
        if (!controller.signal.aborted) timer = setTimeout(poll, 2000);
      }
    }
    setHistory([]);
    poll();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [rank]);
  return { status, history, error };
}
