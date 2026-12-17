// Bombadil specification for the hosted demo's static export (#233).
//
// Bombadil drives a real browser around `out/` (from `npm run build`) at random (clicks, typing, scrolling,
// back/reload and viewport resizes) and checks every property below in each state it reaches. CI runs it on every
// PR through argus-ci's reusable bombadil.yml (.github/workflows/ci.yml, job `bombadil`); locally:
//
//   npx next build && python3 -m http.server -d out -b 127.0.0.1 4173 &
//   docker run --rm --network host -v "$PWD":/w -w /w antithesishq/bombadil:0.7.10 \
//     browser test --headless --no-sandbox --time-limit 3m --output-path /w/bombadil-output \
//     http://127.0.0.1:4173/ bombadil/spec.ts
//
// `next build`, not `npm run build`: Bombadil rewrites inline scripts to instrument them, so their hashes no longer
// match the export's hash CSP, the browser blocks them and React never hydrates (every click is then a no-op, and
// every property here holds vacuously). `--instrument-javascript files` keeps the CSP build working; the CI job can
// use it once argus-ci's bombadil.yml passes it through.
//
// A violation exits 2 and prints a `--reproduce` command; `bombadil browser inspect bombadil-output` steps through
// the trace. The demo is a recorded tape with no backend, so random clicks can't change anything but the view.
//
// Extractors run inside the page, so each one must be self-contained (no module-scope helpers) and return JSON.
// The grid marks what this reads with data attributes (EvalGrid.tsx): `data-variant-label` on each variant row's
// label, `data-prompt-col` on each prompt column header, `data-tile` on each grid tile and `data-verdict-glyph` on
// its verdict mark.

import { always, eventually, now } from "@antithesishq/bombadil";
import { actions, extract, weighted } from "@antithesishq/bombadil/browser";
import { defaultActions } from "@antithesishq/bombadil/browser/defaults";

// Uncaught exceptions, unhandled rejections, console errors (which include CSP violation reports) and HTTP
// 4xx/5xx: a static export should produce none.
export {
  noConsoleErrors,
  noHttpErrorCodes,
  noUncaughtExceptions,
  noUnhandledPromiseRejections,
} from "@antithesishq/bombadil/browser/defaults/properties";

const page = extract((state) => {
  const doc = state.document;
  const seedButtons = Array.from(doc.querySelectorAll('[role="group"][aria-label="Seed"] button'));
  const pressed = seedButtons.filter((b) => b.getAttribute("aria-pressed") === "true");
  const variants = Array.from(doc.querySelectorAll("[data-variant-label]")).map((el) => (el.textContent ?? "").trim());
  const promptCols = doc.querySelectorAll("[data-prompt-col]").length;

  // Each tile: exactly one glyph, a known mark, and the colour class that mark goes with.
  const tone: Record<string, string> = { "✓": "text-success", "?": "text-warning", "✕": "text-error" };
  const badTiles = Array.from(doc.querySelectorAll("[data-tile]")).filter((tile) => {
    const glyphs = tile.querySelectorAll("[data-verdict-glyph]");
    if (glyphs.length !== 1) return true;
    const mark = (glyphs[0].textContent ?? "").trim();
    const want = tone[mark];
    if (!want) return true;
    return Object.values(tone).some((cls) => glyphs[0].classList.contains(cls) !== (cls === want));
  }).length;

  const dialog = doc.querySelector("dialog.lightbox") as HTMLDialogElement | null;
  const open = dialog !== null && dialog.open;
  const title = open ? (doc.getElementById("lightbox-title")?.textContent ?? "").trim() : "";
  // An evaluated image's title is "<variant> · prompt <n> · seed <s>"; a held-out reference's is not.
  const m = /^(.*) · prompt (\d+) · seed (\S+)$/.exec(title);
  const earlier = open ? (dialog!.querySelector('button[aria-label="Earlier checkpoint"]') as HTMLButtonElement | null) : null;
  const later = open ? (dialog!.querySelector('button[aria-label="Later checkpoint"]') as HTMLButtonElement | null) : null;
  const img = open ? (dialog!.querySelector("img") as HTMLImageElement | null) : null;

  const charts = Array.from(doc.querySelectorAll('figure svg[role="img"]'));

  return {
    seedButtons: seedButtons.length,
    pressedCount: pressed.length,
    pressedSeed: pressed.length === 1 ? (pressed[0].textContent ?? "").trim() : null,
    variants,
    promptCols,
    tiles: doc.querySelectorAll("[data-tile]").length,
    badTiles,
    open,
    eval: m !== null,
    titleVariant: m ? m[1] : null,
    titlePrompt: m ? Number(m[2]) : null,
    titleSeed: m ? m[3] : null,
    earlierDisabled: earlier ? earlier.disabled : null,
    laterDisabled: later ? later.disabled : null,
    imgSrc: img ? img.getAttribute("src") : null,
    imgLoaded: img ? img.complete && img.naturalWidth > 0 : null,
    charts: charts.length,
    unlabelledCharts: charts.filter((svg) => !(svg.getAttribute("aria-label") ?? "").trim()).length,
  };
});

// The seed picker always has exactly one seed pressed: the one every tile shows.
export const exactlyOneSeedPressed = always(() => page.current.seedButtons === 0 || page.current.pressedCount === 1);

// While an evaluated image is open, its title names the pressed seed and a prompt that is one of the grid's columns.
export const lightboxMatchesTheGrid = always(() => {
  const p = page.current;
  if (!p.open || !p.eval) return true;
  return p.titleSeed === p.pressedSeed && p.titlePrompt !== null && p.titlePrompt >= 1 && p.titlePrompt <= p.promptCols;
});

// The lightbox names a variant row of the grid, and "Earlier checkpoint" is disabled exactly on the first row,
// "Later checkpoint" exactly on the last.
export const checkpointButtonsFollowTheRow = always(() => {
  const p = page.current;
  if (!p.open || !p.eval) return true;
  const row = p.variants.indexOf(p.titleVariant ?? "");
  return row >= 0 && p.earlierDisabled === (row === 0) && p.laterDisabled === (row === p.variants.length - 1);
});

// Every grid tile shows exactly one verdict glyph, in the colour that verdict goes with.
export const oneVerdictGlyphPerTile = always(() => page.current.badTiles === 0);

// The open lightbox's image has a source, and it loads (decoding a 1024 px WebP can take a moment).
export const lightboxImageLoads = always(
  now(() => page.current.open && !page.current.imgLoaded).implies(
    eventually(() => !page.current.open || page.current.imgLoaded === true).within(5, "seconds"),
  ),
);
export const lightboxImageHasASource = always(() => !page.current.open || !!page.current.imgSrc);

// Every score chart carries a non-empty accessible label (its numbers, for a screen reader).
export const scoreChartsAreLabelled = always(() => page.current.unlabelledCharts === 0);

// Bombadil's default actions, plus an occasional resize between a small phone and a desktop.
const resize = actions(() => [{ SetViewport: { width: [360, 1280], height: [640, 900] } }]);

export const proofActions = weighted([
  [95, defaultActions],
  [5, resize],
]);
