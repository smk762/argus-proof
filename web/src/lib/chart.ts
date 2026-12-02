// The score chart's geometry, kept pure so it can be tested: a panel per metric, steps on x, the metric on y.

export interface Panel {
  width: number;
  height: number;
  left: number;
  right: number;
  top: number;
  bottom: number;
}

export const PANEL: Panel = { width: 300, height: 176, left: 34, right: 12, top: 16, bottom: 26 };

/**
 * A y-range that holds every value and the baseline, padded and snapped to 0.05. Clamped to [0, 1] when the
 * values lie inside it (clamping data outside would invert or collapse the range); [0, 1] for a panel with no
 * values yet.
 */
export function yRange(values: number[]): [number, number] {
  const finite = values.filter(Number.isFinite);
  if (finite.length === 0) return [0, 1];
  const lo = Math.min(...finite);
  const hi = Math.max(...finite);
  const pad = Math.max((hi - lo) * 0.12, 0.02);
  const snap = (x: number, f: (n: number) => number) => f(x / 0.05) * 0.05;
  const padded: [number, number] = [snap(lo - pad, Math.floor), snap(hi + pad, Math.ceil)];
  if (lo < 0 || hi > 1) return padded;
  return [Math.max(0, padded[0]), Math.min(1, padded[1])];
}

/**
 * Gridline values at a "nice" step (1, 2, 2.5 or 5 times a power of ten), the smallest that gives at most five lines,
 * at any scale: 0.05, 0.1, 0.2 or 0.25 across [0, 1], and 5, 10 or 250 for a metric in the tens or thousands.
 */
export function ticks([lo, hi]: [number, number]): number[] {
  const span = hi - lo;
  if (!(span > 0) || !Number.isFinite(span)) return Number.isFinite(lo) ? [lo] : [];
  const unit = 10 ** Math.floor(Math.log10(span / 4));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * unit).find((s) => span / s <= 4 + 1e-9)!;
  const out: number[] = [];
  for (let k = Math.ceil(lo / step - 1e-9); k * step <= hi + 1e-9 * step; k++) out.push(Number((k * step).toPrecision(12)));
  return out;
}

export function scales(steps: number[], range: [number, number], p: Panel = PANEL) {
  const x0 = p.left + 14;
  const x1 = p.width - p.right - 14;
  const x = (i: number) => (steps.length === 1 ? (x0 + x1) / 2 : x0 + ((x1 - x0) * i) / (steps.length - 1));
  const y = (v: number) => p.top + (p.height - p.top - p.bottom) * (1 - (v - range[0]) / (range[1] - range[0]));
  return { x, y };
}
