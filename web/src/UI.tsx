import type { ReactNode } from "react";
import { fmt } from "./model";
export function Panel({
  title,
  children,
}: {
  title: string;
  children: ReactNode;
}) {
  return (
    <section className="panel">
      <h2>{title}</h2>
      {children}
    </section>
  );
}
export function Stat({ label, value }: { label: string; value: ReactNode }) {
  return (
    <div className="stat">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}
export function Meter({ percent }: { percent: number | undefined }) {
  return (
    <div className="meter" title={fmt(percent) + "%"}>
      <i style={{ width: Math.min(100, Math.max(percent ?? 0, 0)) + "%" }} />
    </div>
  );
}
export function Pill({ ok, children }: { ok: boolean; children: ReactNode }) {
  return (
    <span className={"pill " + (ok ? "ok" : "warn")}>
      <i />
      {children}
    </span>
  );
}
