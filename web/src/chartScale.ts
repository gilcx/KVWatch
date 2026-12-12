// Choose human-readable ticks near four intervals, always including the peak.
export function valueAxis(peak: number, percent: boolean) {
  const target = (peak || (percent ? 100 : 1)) / 4;
  const magnitude = 10 ** Math.floor(Math.log10(target));
  const factor = [1, 2, 2.5, 5, 10].find((n) => n * magnitude >= target) ?? 10;
  const step = factor * magnitude;
  const upper = Math.ceil(peak / step || 4) * step;
  const max = percent && peak <= 100 ? Math.min(100, upper) : upper;
  const ticks = Array.from(
    { length: Math.ceil(max / step) },
    (_, i) => i * step,
  );
  return { max, ticks: [...ticks.filter((v) => v < max), max] };
}
