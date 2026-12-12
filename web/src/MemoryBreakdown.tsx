import { fmt, type Engine, type GPU } from "./model";
import { memorySegments } from "./memory";
function size(bytes: number) {
  if (bytes >= 2 ** 26) return fmt(bytes / 2 ** 30, 2) + " GiB";
  if (bytes >= 2 ** 20) return fmt(bytes / 2 ** 20, 1) + " MiB";
  return fmt(bytes / 1024, 1) + " KiB";
}
export function MemoryBreakdown({
  gpu,
  engine,
  devices,
}: {
  gpu: GPU;
  engine: Engine;
  devices: number;
}) {
  const { parts, total, note } = memorySegments(gpu, engine, devices);
  return (
    <>
      <div className="allocation" aria-hidden="true">
        {parts.map((p) => (
          <span
            key={p.label}
            title={p.label + " · " + size(p.bytes)}
            style={{
              width: (100 * p.bytes) / total + "%",
              background: p.color,
            }}
          />
        ))}
      </div>
      <div className="memory-scale">
        <span>0 GiB</span>
        <span>{size(total / 2)}</span>
        <span>{size(total)}</span>
      </div>
      <div
        className="legend"
        aria-label={"GPU " + gpu.index + " memory breakdown"}
      >
        {parts.map((p) => (
          <span key={p.label}>
            <i style={{ background: p.color }} />
            {p.label} {size(p.bytes)}
          </span>
        ))}
      </div>
      {note && <small>{note}</small>}
    </>
  );
}
