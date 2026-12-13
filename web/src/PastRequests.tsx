import { fmt, type CompletedRequest } from "./model";
import { Panel } from "./UI";

export function PastRequests({
  rows,
}: {
  rows: CompletedRequest[] | null | undefined;
}) {
  return (
    <Panel title="Past requests">
      {rows?.length ? (
        <>
          <div
            className="scroll past-requests"
            tabIndex={0}
            aria-label="Finished request history"
          >
            <table>
              <thead>
                <tr>
                  {[
                    "Request ID",
                    "Finished",
                    "Input",
                    "Output",
                    "Time",
                    "Peak KV / GPU",
                    "TTFT",
                    "Computed tok/s",
                    "Output tok/s",
                  ].map((h) => (
                    <th key={h}>{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => (
                  <tr key={r.id}>
                    <td>
                      <span className="past-id mono" tabIndex={0} title={r.id}>
                        {r.id}
                      </span>
                      <small>{r.reason.replaceAll("_", " ")}</small>
                    </td>
                    <td title={new Date(r.finished * 1000).toLocaleString()}>
                      {new Date(r.finished * 1000).toLocaleTimeString()}
                    </td>
                    <td>
                      {fmt(r.prompt, 0)}
                      {r.computed != null && <small>{fmt(r.computed, 0)} computed</small>}
                    </td>
                    <td>{fmt(r.output, 0)}</td>
                    <td>{fmt(r.seconds, 3)} s</td>
                    <td>
                      {r.peak_bytes == null
                        ? "—"
                        : fmt(r.peak_bytes / 2 ** 30, 3) + " GiB"}
                      {r.peak_percent != null && (
                        <small>{fmt(r.peak_percent, 2)}% of pool</small>
                      )}
                    </td>
                    <td>
                      {r.ttft == null ? "—" : fmt(r.ttft, 3) + " s"}
                    </td>
                    <td>
                      {r.computed_rate == null
                        ? "—"
                        : fmt(r.computed_rate, 0)}
                    </td>
                    <td>{fmt(r.output_rate)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <details>
            <summary>How these values are measured</summary>
            <p>
              Latest 100 finished IDs for this engine, newest first. Time runs
              from arrival to finish. Peak KV is the largest per-GPU footprint
              observed during sampling or just before release, including shared
              blocks. TTFT runs from request arrival to the first output
              token, including queue time. Computed tok/s divides the prompt
              tokens vLLM reports as locally computed by the elapsed time from
              first scheduling to first output. This interval includes time
              spent sharing the engine with other requests. Output tok/s counts tokens after
              the first output batch over the remaining decode time. A dash
              means the interval could not be measured.
            </p>
          </details>
        </>
      ) : (
        <p className="empty">
          {rows
            ? "No requests have finished since this engine started."
            : "Finished-request telemetry unavailable."}
        </p>
      )}
    </Panel>
  );
}
