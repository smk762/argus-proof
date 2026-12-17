// The evaluation grid's layout, kept pure so it can be tested: a label column, then one column per prompt.

/** The refs row(s): refs in lines of `cols` (a longer list continues on the next line), each line padded with empty
 * cells to `cols` so the variant rows below start in the label column, whatever the ref and prompt counts. */
export function refLines<T>(refs: T[], cols: number): { items: { ref: T; index: number }[]; pad: number }[] {
  const n = Math.max(1, cols);
  const lines: { items: { ref: T; index: number }[]; pad: number }[] = [];
  for (let i = 0; i < refs.length; i += n) {
    const items = refs.slice(i, i + n).map((ref, j) => ({ ref, index: i + j }));
    lines.push({ items, pad: n - items.length });
  }
  return lines;
}

/** The grid's column count after the label column: the tape's prompt count (at least one). */
export function gridCols(prompts: number): number {
  return Math.max(1, prompts);
}

// The grid's column count as a class that sets --cols. Never an inline style: the page's CSP (style-src 'self') blocks
// the style="--cols:8" React renders, and hydration doesn't re-apply a style that matches, so the grid collapsed into
// one column. Every class is spelled out here so Tailwind generates it.
const COLS_CLASS = [
  "[--cols:1]",
  "[--cols:2]",
  "[--cols:3]",
  "[--cols:4]",
  "[--cols:5]",
  "[--cols:6]",
  "[--cols:7]",
  "[--cols:8]",
  "[--cols:9]",
  "[--cols:10]",
  "[--cols:11]",
  "[--cols:12]",
  "[--cols:13]",
  "[--cols:14]",
  "[--cols:15]",
  "[--cols:16]",
] as const;

/** The class that sets the grid's --cols to *cols* columns. A tape with more prompts than it covers fails the build. */
export function colsClass(cols: number): string {
  const cls = COLS_CLASS[cols - 1];
  if (!cls) throw new Error(`the evaluation grid lays out 1 to ${COLS_CLASS.length} prompt columns, not ${cols}`);
  return cls;
}
