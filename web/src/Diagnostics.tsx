import { fmt, type Engine, type GPU, type Point } from "./model";
import { Panel, Stat } from "./UI";

import { History } from "./History";
import { MemoryBreakdown } from "./MemoryBreakdown";

export function Diagnostics({
  e,
  gpus,
  points,
}: {
  e: Engine;
  gpus: GPU[] | null;
  points: Point[];
}) {
  return (
    <>
      <Panel title="GPU memory">
        <div className="device-grid">
          {gpus?.map((g) => (
            <div className="device-card" key={g.index}>
              <h3>
                GPU {g.index} <small>{g.name}</small>
              </h3>
              <MemoryBreakdown gpu={g} engine={e} devices={gpus?.length ?? 0} />
              <div className="device-readings">
                <Stat
                  label="Used / total"
                  value={
                    fmt(g.used_mib / 1024) +
                    " / " +
                    fmt(g.total_mib / 1024) +
                    " GiB"
                  }
                />
                <Stat label="GPU utilization" value={fmt(g.util) + "%"} />
                <Stat
                  label="Temperature"
                  value={fmt(g.temperature_c) + " °C"}
                />
                <Stat label="Power draw" value={fmt(g.power_w) + " W"} />
                <Stat label="SM clock" value={fmt(g.sm_clock_mhz) + " MHz"} />
              </div>
            </div>
          ))}
        </div>
        {!gpus?.length && <p>GPU telemetry unavailable</p>}
      </Panel>
      <Panel title="Scheduler pressure">
        <div className="pressure-readings">
          <Stat label="Waiting" value={fmt(e.values.num_requests_waiting)} />
          <Stat
            label="Lifetime preemptions"
            value={fmt(e.values.num_preemptions_total)}
          />
          <Stat label="Mean queue time" value={fmt(e.rates.queue_ms) + " ms"} />
          <Stat label="Mean end-to-end" value={fmt(e.rates.e2e_ms) + " ms"} />
        </div>
      </Panel>
      <History points={points} />
    </>
  );
}
