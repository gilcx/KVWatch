import type { Point } from "./model";

export function draftPositions(points: Point[]) {
  const totals = new Map<number, { accepted: number; drafts: number }>();
  for (const [i, point] of points.entries()) {
    const previous = points[i - 1]?.values;
    const current = point.values;
    for (const [key, count] of Object.entries(current)) {
      const match = /^accepted_position_(\d+)$/.exec(key);
      if (!match || count == null) continue;
      const position = Number(match[1]) + 1;
      if (!totals.has(position))
        totals.set(position, { accepted: 0, drafts: 0 });
      const baseline = previous?.[key];
      const drafts = current.spec_decode_num_drafts_total;
      const priorDrafts = previous?.spec_decode_num_drafts_total;
      if (baseline == null || drafts == null || priorDrafts == null) continue;
      const observations = drafts - priorDrafts,
        accepted = count - baseline;
      if (observations <= 0 || accepted < 0 || accepted > observations)
        continue;
      const total = totals.get(position)!;
      total.accepted += accepted;
      total.drafts += observations;
    }
  }
  return [...totals]
    .sort(([a], [b]) => a - b)
    .map(([position, { accepted, drafts }]) => ({
      position,
      accepted,
      drafts,
      percent: drafts ? (100 * accepted) / drafts : null,
    }));
}
