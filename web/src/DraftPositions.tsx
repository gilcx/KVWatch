import { fmt, type Point } from "./model";
import { draftPositions } from "./positions";

export function DraftPositions({
  points,
  minutes,
  compact = false,
}: {
  points: Point[];
  minutes: number;
  compact?: boolean;
}) {
  const bars = draftPositions(points);
  return (
    <section className={compact ? "position-compact" : "chart position-chart"}>
      <h3>
        Draft acceptance by position{" "}
        {compact && <small>· last {minutes} min</small>}
      </h3>
      {bars.length ? (
        <div className="position-bars">
          <div className="position-scale" aria-hidden="true">
            <strong>&nbsp;</strong>
            <div className="position-track">
              <span>100%</span>
              {!compact && <span>50%</span>}
              <span>0%</span>
            </div>
          </div>
          {bars.map((p) => (
            <div
              key={p.position}
              className="position-column"
              title={
                p.drafts
                  ? fmt(p.accepted) + " accepted / " + fmt(p.drafts) + " drafts"
                  : "No drafts observed"
              }
            >
              <strong>{p.percent == null ? "—" : fmt(p.percent) + "%"}</strong>
              <div className="position-track">
                <i style={{ height: (p.percent ?? 0) + "%" }} />
              </div>
              <small>P{p.position}</small>
            </div>
          ))}
        </div>
      ) : (
        <p className="empty">Awaiting per-position metrics</p>
      )}
      {!compact && (
        <small>
          Last {minutes} min · accepted at each position ÷ drafts for the
          selected engine
        </small>
      )}
    </section>
  );
}
