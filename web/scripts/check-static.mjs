// Post-build check for the hosted demo (`make pages`): the export is pure static files, and it publishes nothing it
// must not.
//
//   - every page carries the hash-based CSP <meta>, and _headers is there for the host
//   - no page or SVG file loads anything from another origin: no <img>, <script>, <link>, <video>, <object>, SVG
//     <image>/<use>, <input type=image>, ... to anywhere else, no <base> that points relative loads there, and no CSS
//     url() or @import to one, in a stylesheet, a <style> block or a style attribute
//   - the tape is in the export, every image it lists is there, and there is no image under tape/ it doesn't list
//   - the tape carries no never-run metric (preference) and no path from the recording host or container
//   - no home or server path, private address or email address in any text file of the export (pages, JS, RSC, JSON)
//   - the whole export stays small (Cloudflare Pages caps a file at 25 MiB; this site aims under 40 MB in all)
//
//   node scripts/check-static.mjs [outDir]   (run by `npm run build`)
import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { join, relative, resolve } from "node:path";
import { pathToFileURL } from "node:url";

import { denylistFromEnv, opsecHits } from "./opsec.mjs";

const list = (dir) =>
  existsSync(dir)
    ? readdirSync(dir, { withFileTypes: true, recursive: true })
        .filter((e) => e.isFile())
        .map((e) => join(e.parentPath, e.name))
    : [];

// Quote-aware: a ">" inside a quoted attribute value doesn't end the tag. A lone quote still reads as text.
const TAG_BODY = String.raw`((?:[^>"']|"[^"]*"|'[^']*'|["'])*)`;
// Every element that fetches a URL attribute, or (<base>) decides where the page's relative URLs resolve.
const LOADING_TAG = new RegExp(
  String.raw`<(img|script|link|source|iframe|video|audio|object|embed|track|image|use|feimage|input|base)\b` + TAG_BODY + ">",
  "gi",
);
// The attributes of those elements that hold a URL (srcset, a list of them, is read on its own).
const URL_ATTRIBUTES = ["src", "href", "xlink:href", "poster", "data"];
const ANY_TAG = new RegExp(String.raw`<([a-z][\w-]*)\b` + TAG_BODY + ">", "gi");
const STYLE_BLOCK = /<style\b[^>]*>([\s\S]*?)<\/style\s*>/gi;
// CSS that fetches: url(...) and @import "..." / @import url(...), whatever the quoting.
const CSS_URL = /url\(\s*(?:"([^"]*)"|'([^']*)'|([^)\s]*))\s*\)|@import\s+(?:"([^"]*)"|'([^']*)')/gi;
// One attribute, double-quoted, single-quoted or unquoted.
const ATTRIBUTE = /([^\s"'<>/=]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+)))?/g;
// A browser reads a backslash as a slash in an http(s) URL, so `\\cdn.example` is protocol-relative too.
const ABSOLUTE = /^\s*(?:[a-z][a-z\d+.-]*:)?[/\\]{2}/i;
// The one absolute URL a page may carry: its own canonical address, which the browser never fetches (#166).
const OWN_ORIGIN = "https://proof.dragonhound.dev/";
const CONTAINER_PATH = /"\/(?:data|models|srv|mnt)\//;
// Text the export may carry page data or build-host paths in. Everything else (WebP, PNG, ICO, fonts) is binary.
const TEXT_FILE = /\.(?:html|js|mjs|cjs|txt|json|css|map|xml|svg|webmanifest|md)$/i;

/** @param {string} attrs the text between a tag's name and its `>` @returns {Map<string, string>} */
function attributes(attrs) {
  const out = new Map();
  for (const [, name, dq, sq, bare] of attrs.matchAll(ATTRIBUTE)) {
    const key = name.toLowerCase();
    // A browser keeps the first of a repeated attribute and drops the rest, so the check reads the same one.
    if (!out.has(key)) out.set(key, dq ?? sq ?? bare ?? "");
  }
  return out;
}

// The named entities that can spell a URL's scheme, slashes, quotes or a whitespace the URL parser drops.
const NAMED_ENTITIES = {
  amp: "&", quot: '"', apos: "'", lt: "<", gt: ">", sol: "/", bsol: "\\", colon: ":", period: ".",
  tab: "\t", newline: "\n", nbsp: "\u00a0", lpar: "(", rpar: ")", commat: "@", percnt: "%", num: "#",
};
const ENTITY = /&(?:#(\d+)|#x([\da-f]+)|([a-z]+));?/gi;

/**
 * *value* as the browser sees it: every numeric character reference and the URL-relevant named ones decoded in one
 * pass (so `&amp;#47;` stays `&#47;`).
 *
 * @param {string} value @returns {string}
 */
function decode(value) {
  return value.replace(ENTITY, (whole, dec, hex, name) => {
    if (name !== undefined) return NAMED_ENTITIES[name.toLowerCase()] ?? whole;
    const code = dec !== undefined ? Number.parseInt(dec, 10) : Number.parseInt(hex, 16);
    return code > 0 && code <= 0x10ffff ? String.fromCodePoint(code) : "\ufffd";
  });
}

/** Whether *url* leaves this origin. The URL parser drops a tab or newline from anywhere in it first. */
const isAbsolute = (url) => ABSOLUTE.test(url.replace(/[\t\n\r]/g, ""));

/**
 * The URLs in *css* that point at another origin: every `url(...)` and `@import`.
 *
 * @param {string} css @returns {string[]}
 */
export function foreignCss(css) {
  const hits = [];
  for (const m of css.matchAll(CSS_URL)) {
    const url = m.slice(1).find((v) => v !== undefined) ?? "";
    if (isAbsolute(url)) hits.push(m[0]);
  }
  return hits;
}

/**
 * Tags in *html* that load from another origin: every URL in `src`, `href`, `poster`, `data` and each `srcset`
 * candidate, whatever the quoting, and any foreign CSS in a `<style>` block or a `style` attribute. A
 * `<link rel="canonical">` to this site's own origin is not a load, in any attribute order.
 *
 * @param {string} html @returns {string[]} the offending tags
 */
export function foreignLoads(html) {
  const hits = [];
  for (const [tag, , rest] of html.matchAll(ANY_TAG)) {
    const style = attributes(rest).get("style");
    if (style && foreignCss(decode(style)).length) hits.push(tag);
  }
  for (const [, css] of html.matchAll(STYLE_BLOCK)) hits.push(...foreignCss(css));
  for (const [tag, name, rest] of html.matchAll(LOADING_TAG)) {
    const attrs = new Map([...attributes(rest)].map(([key, value]) => [key, decode(value)]));
    const urls = URL_ATTRIBUTES.map((key) => attrs.get(key));
    for (const candidate of (attrs.get("srcset") ?? "").split(",")) urls.push(candidate.trim().split(/\s+/)[0]);
    const rel = (attrs.get("rel") ?? "").toLowerCase().split(/\s+/);
    const ownCanonical = (url) => name.toLowerCase() === "link" && rel.includes("canonical") && url.startsWith(OWN_ORIGIN);
    if (urls.some((url) => url && isAbsolute(url) && !(url === attrs.get("href") && ownCanonical(url))))
      hits.push(tag);
  }
  return hits;
}

/**
 * Opsec problems in one exported file's text: the deny-list and private paths/addresses/emails, and a path from the
 * recording container. Run over every text file in the export, not only the pages: JS chunks, RSC payloads and JSON
 * embed the same page data.
 *
 * @param {string} file @param {string} text @param {string[]} denylist @returns {string[]}
 */
export function textProblems(file, text, denylist) {
  const problems = [];
  if (CONTAINER_PATH.test(text)) problems.push(`${file} carries a container path`);
  for (const hit of opsecHits(text, denylist)) problems.push(`${file}:${hit.line}: ${hit.kind} (${hit.match})`);
  return problems;
}

/**
 * Every check above over the export in *out*.
 *
 * @param {string} out @param {string[]} denylist @returns {{problems: string[], files: string[], total: number}}
 */
export function checkExport(out, denylist) {
  const problems = [];
  const files = list(out);
  for (const file of files.filter((f) => /\.(?:html|svg)$/i.test(f))) {
    const markup = readFileSync(file, "utf8");
    if (file.endsWith(".html") && !markup.includes('http-equiv="Content-Security-Policy"'))
      problems.push(`${file} has no CSP <meta>`);
    // An SVG file fetches through <image>/<use> and its CSS as a page does.
    for (const tag of foreignLoads(markup)) problems.push(`${file} loads from another origin: ${tag.slice(0, 120)}`);
  }
  for (const file of files.filter((f) => f.endsWith(".css")))
    for (const url of foreignCss(readFileSync(file, "utf8")))
      problems.push(`${file} loads from another origin: ${url.slice(0, 120)}`);
  for (const file of files.filter((f) => TEXT_FILE.test(f)))
    problems.push(...textProblems(file, readFileSync(file, "utf8"), denylist));
  if (!existsSync(join(out, "_headers"))) problems.push("no _headers file");

  const root = join(out, "tape");
  const tapeJson = join(root, "tape.json");
  if (!existsSync(tapeJson)) problems.push(`no tape at ${tapeJson}`);
  else {
    const tape = JSON.parse(readFileSync(tapeJson, "utf8"));
    const listed = new Set(["tape.json"]);
    const want = (path) => {
      listed.add(path);
      if (!existsSync(join(root, path))) problems.push(`tape file missing: ${path}`);
    };
    for (const v of tape.variants)
      for (const run of v.runs)
        for (const im of run.images) {
          want(im.tile);
          want(im.full);
          if ("preference" in im.metrics) problems.push(`${im.image_id} carries the never-run preference metric`);
        }
    for (const r of tape.refs) {
      want(r.tile);
      want(r.full);
    }
    for (const t of tape.train) want(t.tile);
    for (const p of tape.token_probe) {
      want(p.ohwx);
      want(p.plain);
    }
    for (const path of list(root)) {
      const rel = relative(root, path);
      if (!listed.has(rel)) problems.push(`tape/${rel} is on disk but the tape doesn't list it`);
      else if (rel !== "tape.json" && !rel.endsWith(".webp")) problems.push(`tape/${rel} is not WebP`);
    }
  }

  const MiB = 1024 * 1024;
  let total = 0;
  for (const file of files) {
    const size = statSync(file).size;
    total += size;
    if (size > 25 * MiB) problems.push(`${file} is ${(size / MiB).toFixed(1)} MiB, over Cloudflare Pages' 25 MiB file cap`);
  }
  if (total > 40 * 1000 * 1000) problems.push(`the export is ${(total / MiB).toFixed(1)} MiB, over the 40 MB budget`);
  return { problems, files, total };
}

// Compared as URLs, so a checkout path with a space or non-ASCII character still runs the check.
if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  let denylist;
  try {
    denylist = denylistFromEnv();
  } catch (error) {
    console.error(`check-static: ${error.message}`);
    process.exit(1);
  }
  const { problems, files, total } = checkExport(process.argv[2] ?? "out", denylist);
  if (problems.length) {
    console.error(`check-static: ${problems.length} problem(s)\n  ${problems.join("\n  ")}`);
    process.exit(1);
  }
  const MiB = 1024 * 1024;
  console.log(
    `check-static: ${files.length} files, ${(total / MiB).toFixed(2)} MiB, pure static, CSP on every page, every tape image listed and present`,
  );
}
