import { useState } from "react";
import { fmt, gib, type Engine, type Row } from "./model";
import { Panel, Stat } from "./UI";

export function Requests({ engine }: { engine: Engine }) {
  const [open, setOpen] = useState("");
  const snap = engine.snapshot;
  const rows = snap?.requests ?? [];
  const chosen = rows.find((r) => r.id === open);
  const bytes = snap?.layout.bytes_per_block;
  const size = (r: Row) =>
    bytes != null && r.unique_blocks != null
      ? gib(bytes * r.unique_blocks)
      : "—";
  return (
    <Panel title="Live requests">
      <div className="overview-metrics">
        <Stat label="Running" value={fmt(engine.values.num_requests_running)} />
        <Stat label="Waiting" value={fmt(engine.values.num_requests_waiting)} />
        <Stat
          label="Completed"
          value={fmt(engine.values.request_success_total)}
        />
      </div>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              {[
                "Request ID",
                "State",
                "Prompt",
                "Output",
                "Context",
                "KV / GPU",
                "Shared blocks",
              ].map((s) => (
                <th key={s}>{s}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.id}>
                <td>
                  <button
                    className="link mono"
                    onClick={() => setOpen(open === r.id ? "" : r.id)}
                  >
                    {r.id}
                  </button>
                </td>
                <td>{r.state}</td>
                <td>{fmt(r.prompt)}</td>
                <td>{fmt(r.output)}</td>
                <td>{fmt(r.context)}</td>
                <td>{size(r)}</td>
                <td>{fmt(r.shared_blocks)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {!rows.length && (
        <p className="empty">
          {["unavailable", "stale"].includes(engine.detail_status)
            ? "Live request detail is unavailable."
            : "No requests in the latest scheduler sample."}
        </p>
      )}
      {chosen && (
        <div className="request-detail">
          <button className="close" onClick={() => setOpen("")}>
            Close
          </button>
          <h3>Request detail</h3>
          <code>{chosen.id}</code>
          <Stat label="Computed tokens" value={fmt(chosen.computed)} />
          <Stat label="Output limit" value={fmt(chosen.limit)} />
          <Stat label="Preemptions" value={fmt(chosen.preemptions)} />
          <Stat
            label="Age at sample"
            value={fmt((snap?.time ?? 0) - chosen.arrival) + " s"}
          />
          <Stat
            label="Unique physical blocks"
            value={fmt(chosen.unique_blocks)}
          />
          {chosen.group_references?.map((n, i) => (
            <Stat key={i} label={"Group " + i + " references"} value={fmt(n)} />
          ))}
        </div>
      )}
    </Panel>
  );
}
