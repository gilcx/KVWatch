import { useState } from "react";
import { createRoot } from "react-dom/client";
import { Overview } from "./Overview";
import { Diagnostics } from "./Diagnostics";
import { DeepDive } from "./DeepDive";
import { Pill } from "./UI";
import { useTelemetry } from "./useTelemetry";
import "./styles.css";

const tabs = ["Overview", "Diagnostics", "Deep Dive"] as const;
function App() {
  const [rank, setRank] = useState("0");
  const [tab, setTab] = useState<(typeof tabs)[number]>("Overview");
  const { status, history, error } = useTelemetry(rank);
  const engines = status?.engines ?? {};
  const e = engines[rank],
    snap = e?.snapshot;
  return (
    <main>
      <header>
        <div className="brand">
          KVWatch <small>v2</small>
        </div>
        <strong>{e?.model}</strong>
        {snap && (
          <span className="muted">
            TP {snap.tp} · PP {snap.pp} · DP {snap.dp}
          </span>
        )}
        <div className="signals">
          {Object.keys(engines).length > 1 && (
            <select
              aria-label="Engine"
              value={rank}
              onChange={(ev) => setRank(ev.target.value)}
            >
              {Object.keys(engines).map((k) => (
                <option key={k} value={k}>
                  Engine {k}
                </option>
              ))}
            </select>
          )}
          <Pill ok={!!e && !error}>vLLM metrics</Pill>
          <Pill ok={!!snap && !error && e.detail_status !== "stale"}>
            Scheduler · {e?.detail_status ?? "offline"}
          </Pill>
        </div>
        <details>
          <summary>Configuration &amp; telemetry sources</summary>
          <p>
            vLLM {status?.version || "—"} · Engine {rank} · Collected{" "}
            {status?.time ? new Date(status.time).toLocaleTimeString() : "—"}
          </p>
          <p>vLLM /metrics · KVWatch /kv-cache · NVIDIA GPU telemetry</p>
        </details>
      </header>
      <nav aria-label="Dashboard views">
        {tabs.map((t) => (
          <button
            key={t}
            aria-current={t === tab ? "page" : undefined}
            onClick={() => setTab(t)}
          >
            {t}
          </button>
        ))}
      </nav>
      {error && (
        <p role="alert" className="alert">
          Dashboard connection lost. {error}
        </p>
      )}
      {Object.entries(status?.errors ?? {}).map(([k, v]) => (
        <p role="status" className="alert" key={k}>
          {k} · {v}
        </p>
      ))}
      {!e ? (
        <p className="empty">
          {status?.time
            ? "Waiting for vLLM engine metrics…"
            : "Connecting to KVWatch…"}
        </p>
      ) : tab === "Overview" ? (
        <Overview e={e} points={history} gpus={status?.gpus ?? null} />
      ) : tab === "Diagnostics" ? (
        <Diagnostics e={e} points={history} gpus={status?.gpus ?? null} />
      ) : (
        <DeepDive e={e} />
      )}
    </main>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
