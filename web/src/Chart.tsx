import { useEffect, useRef, useState } from "react";
import { fmt, type Point } from "./model";
import { valueAxis } from "./chartScale";

const clock = new Intl.DateTimeFormat(undefined, {
  hour: "2-digit",
  minute: "2-digit",
  second: "2-digit",
  hourCycle: "h23",
});

export function Chart({
  points: history,
  interval = false,
  metric,
  label,
  unit,
  color,
}: {
  points: Point[];
  interval?: boolean;
  metric: string;
  label: string;
  unit: string;
  color: string;
}) {
  const host = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(320);
  const [cursor, setCursor] = useState<number | null>(null);
  useEffect(() => {
    const observer = new ResizeObserver(([entry]) =>
      setWidth(entry.contentRect.width),
    );
    if (host.current) observer.observe(host.current);
    return () => observer.disconnect();
  }, []);
  // The first visible timestamp anchors the left edge of the first full interval.
  const points = interval ? history.slice(1) : history;
  const total = interval
    ? points.reduce((sum, point, i) => {
        const rate = point.values[metric];
        if (rate == null) return sum;
        return sum + (rate * (point.time - history[i].time)) / 1000;
      }, 0)
    : 0;
  const samples = points.filter((p) => Number.isFinite(p.values[metric]));
  const peak = samples.reduce<Point | undefined>(
    (best, p) => (!best || p.values[metric]! > best.values[metric]! ? p : best),
    undefined,
  );
  const axisUnit = unit.split(" · ")[0];
  const axis = valueAxis(peak?.values[metric] ?? 0, axisUnit === "%");
  const tickFormat = new Intl.NumberFormat(undefined, {
    notation: "compact",
    maximumSignificantDigits: 3,
  });
  const tickLabel = (v: number) =>
    tickFormat.format(v) + (axisUnit === "%" ? "%" : "");
  const left = Math.max(...axis.ticks.map((v) => tickLabel(v).length)) * 7 + 12;
  const right = Math.max(left + 1, width - 8),
    top = 12,
    bottom = 100;
  const start = history[0]?.time ?? 0,
    end = points.at(-1)?.time ?? start;
  const x = (time: number) =>
    left + ((time - start) / Math.max(end - start, 1)) * (right - left);
  const y = (value: number) => bottom - (value / axis.max) * (bottom - top);
  let move = true;
  const path = points
    .map((p, i) => {
      const value = p.values[metric];
      if (value == null || !Number.isFinite(value)) {
        move = true;
        return "";
      }
      if (interval) {
        const height = y(value);
        const edge = move ? `M${x(history[i].time)} ${height}` : `V${height}`;
        move = false;
        return `${edge}H${x(p.time)}`;
      }
      const command = move ? "M" : "L";
      move = false;
      return (
        command +
        x(p.time).toFixed(2) +
        " " +
        y(value).toFixed(2) +
        (command === "M" ? " l0.01 0" : "")
      );
    })
    .join(" ");
  // Keep short runs and isolated observations visible even in a dense window.
  const markers = points.filter((point, i) => {
    if (!Number.isFinite(point.values[metric])) return false;
    const before = points[i - 1],
      after = points[i + 1];
    if (
      !before ||
      !after ||
      !Number.isFinite(before.values[metric]) ||
      !Number.isFinite(after.values[metric])
    )
      return true;
    return (
      x(point.time) - x(before.time) >= 12 &&
      x(after.time) - x(point.time) >= 12
    );
  });
  const tickCount =
    end === start
      ? 1
      : Math.min(width < 350 ? 3 : 5, Math.floor((end - start) / 1000) + 1);
  const times = Array.from(
    { length: tickCount },
    (_, i) => start + ((end - start) * i) / Math.max(tickCount - 1, 1),
  );
  const selected =
    cursor == null || cursor < start || cursor > end
      ? undefined
      : interval
        ? points.find((point) => point.time >= cursor)
        : points.reduce((a, b) =>
          Math.abs(b.time - cursor) < Math.abs(a.time - cursor) ? b : a,
        );
  const observed = selected ?? points.at(-1);
  return (
    <div className="chart" ref={host}>
      <h3>
        {label} <small>{unit}</small>
      </h3>
      {peak ? (
        <>
          <strong>
            {fmt(observed?.values[metric], 3)} {axisUnit}
          </strong>
          {observed && <small> · {clock.format(observed.time)}</small>}
          <svg
            viewBox={`0 0 ${width} 126`}
            className="time-plot"
            role="img"
            aria-label={label + " over time"}
            tabIndex={0}
            onPointerMove={(ev) => {
              const rect = ev.currentTarget.getBoundingClientRect();
              const pos = ((ev.clientX - rect.left) * width) / rect.width;
              setCursor(
                start +
                  Math.max(0, Math.min(1, (pos - left) / (right - left))) *
                    (end - start),
              );
            }}
            onPointerLeave={() => setCursor(null)}
            onBlur={() => setCursor(null)}
            onKeyDown={(ev) => {
              if (ev.key === "Escape") {
                setCursor(null);
                return;
              }
              if (!["ArrowLeft", "ArrowRight"].includes(ev.key)) return;
              ev.preventDefault();
              const i = selected ? points.indexOf(selected) : points.length - 1;
              setCursor(
                points[
                  Math.max(
                    0,
                    Math.min(
                      points.length - 1,
                      i + (ev.key === "ArrowLeft" ? -1 : 1),
                    ),
                  )
                ].time,
              );
            }}
          >
            <title>
              {label} in {axisUnit}. Hover or use arrow keys to inspect samples.
            </title>
            {axis.ticks.map((v) => (
              <g key={v}>
                <line
                  x1={left}
                  x2={right}
                  y1={y(v)}
                  y2={y(v)}
                  className="plot-grid"
                />
                <text x={left - 5} y={y(v)} dy=".32em" textAnchor="end">
                  {tickLabel(v)}
                </text>
              </g>
            ))}
            <path
              d={`M${left} ${top}V${bottom}H${right}`}
              className="plot-axis"
            />
            {times.map((t, i) => (
              <g key={t}>
                <line
                  x1={x(t)}
                  x2={x(t)}
                  y1={bottom}
                  y2={bottom + 4}
                  className="plot-axis"
                />
                <text
                  x={x(t)}
                  y={bottom + 18}
                  textAnchor={
                    i === 0
                      ? "start"
                      : i === times.length - 1
                        ? "end"
                        : "middle"
                  }
                >
                  {clock.format(t)}
                </text>
              </g>
            ))}
            <path
              d={path}
              fill="none"
              stroke={color}
              strokeWidth="2"
              strokeLinecap="round"
            />
            {markers.map((point) => (
              <circle
                key={point.time}
                cx={x(point.time)}
                cy={y(point.values[metric]!)}
                r="4"
                fill={color}
                stroke="var(--panel2)"
                strokeWidth="1"
              />
            ))}
            {selected && (
              <g>
                <line
                  x1={x(selected.time)}
                  x2={x(selected.time)}
                  y1={top}
                  y2={bottom}
                  stroke="var(--muted)"
                  strokeDasharray="3 3"
                />
                {selected.values[metric] != null && (
                  <circle
                    cx={x(selected.time)}
                    cy={y(selected.values[metric]!)}
                    r="5.5"
                    fill={color}
                  />
                )}
              </g>
            )}
          </svg>
          <small>
            Peak {fmt(peak.values[metric], 3)} {axisUnit} ·{" "}
            {clock.format(peak.time)}
            {interval && <> · {fmt(total, 0)} tokens in measured intervals</>}
          </small>
        </>
      ) : (
        <p className="empty">Awaiting observations</p>
      )}
    </div>
  );
}
