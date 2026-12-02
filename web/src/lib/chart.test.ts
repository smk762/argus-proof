import { describe, expect, it } from "vitest";

import { PANEL, scales, ticks, yRange } from "./chart";

describe("score chart geometry", () => {
  it("holds every value and the baseline, padded, inside [0, 1]", () => {
    const [lo, hi] = yRange([0.47, 0.41, 0.11]);
    expect(lo).toBeLessThan(0.11);
    expect(hi).toBeGreaterThan(0.47);
    expect(lo).toBeGreaterThanOrEqual(0);
    expect(yRange([0.99, 1.0])[1]).toBe(1);
  });

  it("falls back to [0, 1] for a panel with no values", () => {
    expect(yRange([])).toEqual([0, 1]);
    expect(yRange([Number.NaN])).toEqual([0, 1]);
  });

  it("keeps a metric outside [0, 1] in an ordered range that holds it", () => {
    for (const values of [[1.5, 1.6], [-0.4, -0.2], [-0.1, 0.5], [0.8, 1.3]]) {
      const [lo, hi] = yRange(values);
      expect(lo).toBeLessThan(hi);
      expect(lo).toBeLessThanOrEqual(Math.min(...values));
      expect(hi).toBeGreaterThanOrEqual(Math.max(...values));
    }
  });

  it("draws at most five gridlines, inside the range", () => {
    for (const r of [yRange([0.11, 0.47]), yRange([0.76, 0.86]), yRange([0.21, 0.88])]) {
      const t = ticks(r);
      expect(t.length).toBeGreaterThan(1);
      expect(t.length).toBeLessThanOrEqual(5);
      for (const v of t) expect(v >= r[0] - 1e-9 && v <= r[1] + 1e-9).toBe(true);
    }
  });

  it("keeps at most five gridlines on a wide range, at any scale", () => {
    for (const r of [[0, 20], [0, 2.5], [-3, 1450], [0, 5000], yRange([120, 4800])] as [number, number][]) {
      const t = ticks(r);
      expect(t.length).toBeGreaterThan(1);
      expect(t.length).toBeLessThanOrEqual(5);
      for (const v of t) expect(v >= r[0] - 1e-9 && v <= r[1] + 1e-9).toBe(true);
    }
    expect(ticks([0, 20])).toEqual([0, 5, 10, 15, 20]);
    expect(ticks([0, 1])).toEqual([0, 0.25, 0.5, 0.75, 1]); // unchanged for a score in [0, 1]
  });

  it("maps the first and last step inside the plot, higher values higher up", () => {
    const { x, y } = scales([320, 640, 960, 1280, 1600], [0, 1]);
    expect(x(0)).toBeGreaterThan(PANEL.left);
    expect(x(4)).toBeLessThan(PANEL.width - PANEL.right);
    expect(y(1)).toBeLessThan(y(0));
  });
});
