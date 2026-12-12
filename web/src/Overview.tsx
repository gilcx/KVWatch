import { fmt, gib, type Engine, type GPU, type Point } from "./model";
import { Meter, Panel, Stat } from "./UI";
import { MemoryBreakdown } from "./MemoryBreakdown";
import { PastRequests } from "./PastRequests";
import { Requests } from "./Requests";
import { DraftPositions } from "./DraftPositions";
import { Chart } from "./Chart";

export function Overview({
  e,
  points,
  gpus,
}: {
  e: Engine;
  points: Point[];
  gpus: GPU[] | null;
}) {
  const usage = e.values.kv_cache_usage_perc;
  const reserved = e.snapshot?.layout.reserved_bytes_per_gpu;
  const cutoff = (points.at(-1)?.time ?? 0) - 5 * 60000;
  const recent = points.filter((p) => p.time >= cutoff);
  const occupancy = recent.map((p) => {
    const fraction = p.values.kv_cache_usage_perc;
    return {
      time: p.time,
      values: { percent: fraction == null ? undefined : fraction * 100 },
    };
  });
  return (
    <>
      {usage != null && usage >= 0.9 && (
        <p className="alert">KV cache occupancy is {fmt(usage * 100)}%.</p>
      )}
      {(e.values.num_requests_waiting ?? 0) > 0 && (
        <p className="alert">
          {fmt(e.values.num_requests_waiting)} requests waiting for scheduling.
        </p>
      )}
      <div className="overview-layout">
        <div className="overview-column">
          <Requests engine={e} />
          <Panel title="Throughput">
            <div className="overview-metrics">
              <Stat label="Input tok/s" value={fmt(e.rates.prefill)} />
              <Stat
                label="Computed input tok/s"
                value={fmt(e.rates.prefill_computed)}
              />
              <Stat label="Output tok/s" value={fmt(e.rates.decode)} />
              <Stat
                label="Requests/s"
                value={fmt(e.rates.requests_per_second)}
              />
            </div>
          </Panel>
          <Panel title="Cache and speculative decoding">
            <div className="scroll">
              <table aria-label="Ratio metrics">
                <thead>
                  <tr>
                    <th>Metric</th>
                    <th>Current</th>
                    <th>Last recorded</th>
                  </tr>
                </thead>
                <tbody>
                  {(
                    [
                      ["Prefix hit rate", e.rates.prefix_hit, e.rates.prefix_hit_cum],
                      ["Draft acceptance", e.rates.acceptance, e.rates.acceptance_cum],
                    ] as const
                  ).map(([label, current, recorded]) => (
                    <tr key={label}>
                      <td>{label}</td>
                      <td>{current == null ? "—" : fmt(current, 1) + "%"}</td>
                      <td>{recorded == null ? "—" : fmt(recorded, 1) + "%"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="hint">
              Current is the last scrape interval; Last recorded is the
              cumulative ratio since engine start.
            </p>
            <Stat
              label="Accepted / draft tokens"
              value={
                fmt(e.values.spec_decode_num_accepted_tokens_total) +
                " / " +
                fmt(e.values.spec_decode_num_draft_tokens_total)
              }
            />
            <DraftPositions points={recent} minutes={5} compact />
          </Panel>
          <PastRequests rows={e.snapshot?.completed} />
        </div>
        <div className="overview-column">
          <Panel title="KV cache">
            <div className="headline">
              {fmt(usage == null ? null : 100 * usage)}
              <small>%</small>
            </div>
            <Meter percent={usage == null ? undefined : 100 * usage} />
            <Stat
              label="Occupied / reserved per GPU"
              value={
                (reserved != null && usage != null
                  ? gib(reserved * usage)
                  : "—") +
                " / " +
                gib(reserved)
              }
            />
            <Stat
              label="Token capacity"
              value={e.config?.kv_cache_size_tokens ?? "—"}
            />
            <Chart
              points={occupancy}
              metric="percent"
              label="KV occupancy · last 5 min"
              unit="%"
              color="#67b7ff"
            />
          </Panel>
          <Panel title="GPU memory">
            {gpus?.map((g) => (
              <div key={g.index}>
                <Stat
                  label={"GPU " + g.index + " · " + g.name}
                  value={
                    fmt(g.used_mib / 1024) +
                    " / " +
                    fmt(g.total_mib / 1024) +
                    " GiB"
                  }
                />
                <MemoryBreakdown
                  gpu={g}
                  engine={e}
                  devices={gpus?.length ?? 0}
                />
              </div>
            ))}
            {!gpus?.length && <p>GPU telemetry unavailable</p>}
          </Panel>
        </div>
      </div>
    </>
  );
}
