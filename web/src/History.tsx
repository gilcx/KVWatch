import { useState } from "react";
import { Chart } from "./Chart";
import { DraftPositions } from "./DraftPositions";
import { type Point } from "./model";
import { Panel } from "./UI";

export function History({ points }: { points: Point[] }) {
  const [minutes, setMinutes] = useState(5);
  const cutoff = (points.at(-1)?.time ?? 0) - minutes * 60000;
  const recent = points.filter((p) => p.time >= cutoff);
  return (
    <Panel title="Performance history">
      <div className="segments" aria-label="History window">
        {[1, 5, 15, 60].map((m) => (
          <button
            key={m}
            aria-pressed={m === minutes}
            onClick={() => setMinutes(m)}
          >
            {m} min
          </button>
        ))}
      </div>
      {recent.length > 0 && (
        <p className="hint">
          {new Date(recent[0].time).toLocaleTimeString()} –{" "}
          {new Date(recent[recent.length - 1].time).toLocaleTimeString()}
        </p>
      )}
      <DraftPositions points={recent} minutes={minutes} />
      <div className="charts">
        {[
          ["decode", "Decode", "tok/s", "#4cc38a"],
          ["prefill", "Total input", "tok/s · includes cache hits", "#8b7cf6"],
          [
            "prefill_measured",
            "Computed input",
            "tok/s · uncached tokens completed across all requests",
            "#f59e0b",
          ],
          ["ttft_ms", "First token", "ms · interval mean", "#67b7ff"],
          ["itl_ms", "Inter-token latency", "ms · interval mean", "#67b7ff"],
          [
            "ttft_p95_ms",
            "First token P95",
            "ms · histogram estimate",
            "#f4a261",
          ],
          [
            "e2e_p95_ms",
            "End-to-end P95",
            "ms · histogram estimate",
            "#f4a261",
          ],
          ["acceptance", "Draft acceptance", "%", "#43b3aa"],
          ["prefix_hit", "Prefix hits", "%", "#7bd88f"],
        ].map(([metric, label, unit, color]) => (
          <Chart
            key={metric}
            {...{ metric, label, unit, color }}
            points={recent}
            interval={metric === "prefill_measured"}
          />
        ))}
      </div>
    </Panel>
  );
}
