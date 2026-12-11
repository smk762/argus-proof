// Post-build check for the hosted demo (`make pages`): the export is pure static files, and it publishes nothing it
// must not.
//
//   - every page carries the hash-based CSP <meta> (a real <meta> in its <head>, with a hashed script-src), and
//     _headers is there for the host
//   - no page or SVG file loads anything from another origin: no src, href (but a link's), srcset, poster, data or background
//     attribute on any tag (SVG's <image>/<use>, <input type=image> and <frame> included) to anywhere else, no
//     <meta http-equiv=refresh> to one, no <base>, and no CSS url(), @import or absolute URL string (image-set(),
//     src()) to one, in a stylesheet, a <style> block or a style attribute, nor in an <iframe
//     srcdoc> document
//   - the tape is in the export, every image it lists is there, and there is no image under tape/ it doesn't list
//   - the tape carries no never-run metric (preference) and no path from the recording host or container
//   - no home or server path, private address or email address in any text file of the export: every file that isn't
//     a known binary format (images, fonts, media) or carries a NUL byte, whatever its extension
//   - the whole export stays small (Cloudflare Pages caps a file at 25 MiB; this site aims under 40 MB in all)
//
//   node scripts/check-static.mjs [outDir]   (run by `npm run build`)
import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { join, relative, resolve } from "node:path";
import { pathToFileURL } from "node:url";

import { denylistFromEnv, opsecHits } from "./opsec.mjs";

const list = (dir) => {
  if (!existsSync(dir)) return [];
  const entries = readdirSync(dir, { withFileTypes: true, recursive: true });
  // A symlink is not a file to Dirent, and readdir does not walk a symlinked directory, so the
  // opsec and size checks would miss it while the host still publishes the target.
  const links = entries.filter((e) => e.isSymbolicLink());
  if (links.length) {
    const names = links.map((e) => join(e.parentPath, e.name));
    throw new Error(`symlink in the export: ${names.join(", ")}`);
  }
  return entries.filter((e) => e.isFile()).map((e) => join(e.parentPath, e.name));
};

// Quote-aware: a ">" inside a quoted attribute value doesn't end the tag. A quote with no closing one after it reads as
// text. Each quote is either the start of a quoted value or a lone one, never both, so an unterminated tag with many
// quotes fails in linear time instead of trying every way to pair them (audit pack-argus-proof-1b9bef132a).
const TAG_BODY = String.raw`((?:[^>"']|"[^"]*"|'[^']*'|"(?![^"]*")|'(?![^']*'))*)`;
const ANY_TAG = new RegExp(String.raw`<([a-z][\w-]*)\b` + TAG_BODY + ">", "gi");
const STYLE_BLOCK = /<style\b[^>]*>([\s\S]*?)<\/style\s*>/gi;
// CSS that fetches: url(...) and @import "..." / @import url(...), whatever the quoting.
const CSS_URL = /url\(\s*(?:"([^"]*)"|'([^']*)'|([^)\s]*))\s*\)|@import\s+(?:"([^"]*)"|'([^']*)')/gi;
// Any CSS string that is an absolute or protocol-relative URL: image-set("…" 1x), src("…") and any other function
// that fetches a bare string (audit pack-argus-proof-67dc9c8267). A relative one stays on the page's origin.
const CSS_STRING = /"([^"]*)"|'([^']*)'/g;
const ABSOLUTE_URL = /^\s*(?:[a-z][a-z\d+.-]*:|[\\/]{2})/i;
// One attribute, double-quoted, single-quoted or unquoted.
const ATTRIBUTE = /([^\s"'<>/=]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+)))?/g;
// The one absolute URL a page may carry: its own canonical address, which the browser never fetches (#166).
const OWN_ORIGIN = "https://proof.dragonhound.dev/";
// What a page's relative URLs resolve against here. Not a name a page can carry, so any absolute URL, the site's own
// included (staging is another origin), reads as foreign.
const BASE = "https://page.invalid/";
// Schemes that load nothing from a network origin.
const LOCAL_SCHEME = new Set(["data:", "blob:", "about:"]);
// Attributes that fetch, on any tag. href is one too, except on the tags where it is a link to follow.
const URL_ATTRS = ["src", "poster", "background"];
const SRCSET_ATTRS = ["srcset", "imagesrcset"];
const LINK_TAGS = new Set(["a", "area"]);
// A recording-container root wherever a path starts: after a quote, a backtick, whitespace, "=", "(", ":" or at the
// start of a line, not only after a double quote (audit pack-argus-proof-59ab9b29bc). Not after a letter, digit, ".",
// "-" or "~", so a URL path such as https://host/data/x isn't one.
const CONTAINER_PATH = /(?<![\w.~-])\/(?:data|models|srv|mnt)\//m;
// Formats that are binary, so the text scan skips them. Every other file is scanned, whatever its extension (or none:
// _headers, _redirects), unless it holds a NUL byte (audit pack-argus-proof-643261822c).
const BINARY_FILE = /\.(?:webp|png|jpe?g|gif|ico|avif|bmp|woff2?|ttf|otf|eot|mp3|mp4|webm|ogg|wav|wasm|pdf|zip|gz|br)$/i;

/** @param {string} attrs the text between a tag's name and its `>` @returns {Map<string, string>} */
function attributes(attrs) {
  const out = new Map();
  for (const [, name, dq, sq, bare] of attrs.matchAll(ATTRIBUTE)) {
    // A repeated attribute keeps its first value, as an HTML parser does: the browser loads that one.
    const key = name.toLowerCase();
    if (!out.has(key)) out.set(key, unescape(dq ?? sq ?? bare ?? ""));
  }
  return out;
}

// The named references that can spell a URL's scheme, slashes, quotes or a whitespace the URL parser drops.
const NAMED = {
  amp: "&", quot: '"', apos: "'", lt: "<", gt: ">", sol: "/", bsol: "\\", colon: ":", period: ".",
  tab: "\t", newline: "\n", nbsp: "\u00a0", lpar: "(", rpar: ")", commat: "@", percnt: "%", num: "#",
};

/** Character references in an attribute value, decoded as the browser does: every numeric one, and the named ones that
 * can spell a URL's quotes, slashes or scheme. */
const unescape = (value) =>
  value.replace(/&(?:#x([\da-f]+)|#(\d+)|([a-z]+));?/gi, (whole, hex, dec, name) => {
    if (hex || dec) {
      const code = parseInt(hex ?? dec, hex ? 16 : 10);
      return code > 0 && code <= 0x10ffff ? String.fromCodePoint(code) : "\ufffd";
    }
    return NAMED[name.toLowerCase()] ?? whole;
  });

/**
 * Whether *url* loads from another origin than the page's. Normalised as a browser does first: tab, CR and LF are
 * dropped anywhere, and a backslash is a slash, so `/\evil.example/x` or `\\evil.example` count; then it is resolved
 * against the page, never matched by prefix.
 *
 * @param {string} url @returns {boolean}
 */
export function isForeign(url) {
  const cleaned = url.replace(/[\t\n\r]/g, "").replace(/\\/g, "/").trim();
  if (!cleaned) return false;
  let resolved;
  try {
    resolved = new URL(cleaned, BASE);
  } catch {
    return true; // a URL the check can't read can't be shown to stay on the page's origin
  }
  return !LOCAL_SCHEME.has(resolved.protocol) && resolved.origin !== new URL(BASE).origin;
}

/** The URL a `<meta http-equiv=refresh>` content sends the page to, or "" if none. */
const refreshUrl = (content) => /^\s*[\d.]*\s*[;,]?\s*(?:url\s*=\s*)?["']?([^"']*)/i.exec(content)?.[1] ?? "";

/**
 * The URLs in *css* that point at another origin: every `url(...)`, `@import` and absolute URL string.
 *
 * @param {string} css @returns {string[]}
 */
export function foreignCss(css) {
  const hits = [];
  for (const m of css.matchAll(CSS_URL)) {
    const url = m.slice(1).find((v) => v !== undefined) ?? "";
    if (isForeign(url)) hits.push(m[0]);
  }
  for (const m of css.matchAll(CSS_STRING)) {
    const value = m[1] ?? m[2];
    if (ABSOLUTE_URL.test(value) && isForeign(value) && !hits.some((hit) => hit.includes(m[0]))) hits.push(m[0]);
  }
  return hits;
}

/**
 * Tags in *html* that load from another origin: on any tag, every URL in `src`, `poster`, `background`, each
 * `srcset` / `imagesrcset` candidate, `href` and `xlink:href` (not on `<a>` / `<area>`) and an `<object>`'s `data`,
 * whatever the quoting or character references, plus a `<meta http-equiv=refresh>` target, any `<base>` (it moves
 * every relative URL on the page), any foreign CSS in a `<style>` block or a `style` attribute, and any of these in
 * the document an `<iframe srcdoc>` carries. A
 * `<link rel="canonical">` to this site's own origin is not a load, in any attribute order.
 *
 * @param {string} html @returns {string[]} the offending tags
 */
export function foreignLoads(html) {
  const hits = [];
  for (const [, css] of html.matchAll(STYLE_BLOCK)) hits.push(...foreignCss(css));
  for (const [tag, rawName, rest] of html.matchAll(ANY_TAG)) {
    const name = rawName.toLowerCase();
    const attrs = attributes(rest);
    if (name === "base") {
      hits.push(tag);
      continue;
    }
    const style = attrs.get("style");
    // An iframe's srcdoc is a document the browser renders and loads from: scan its (already decoded) markup too.
    const srcdoc = attrs.get("srcdoc");
    if ((style && foreignCss(style).length) || (srcdoc && foreignLoads(srcdoc).length)) {
      hits.push(tag);
      continue;
    }
    const urls = URL_ATTRS.map((a) => attrs.get(a));
    for (const a of SRCSET_ATTRS)
      for (const candidate of (attrs.get(a) ?? "").split(",")) urls.push(candidate.trim().split(/\s+/)[0]);
    if (name === "object") urls.push(attrs.get("data"));
    if (name === "meta" && (attrs.get("http-equiv") ?? "").toLowerCase() === "refresh")
      urls.push(refreshUrl(attrs.get("content") ?? ""));
    if (!LINK_TAGS.has(name)) {
      const rel = (attrs.get("rel") ?? "").toLowerCase().split(/\s+/);
      const href = attrs.get("href");
      const ownCanonical = name === "link" && rel.includes("canonical") && href?.startsWith(OWN_ORIGIN);
      if (!ownCanonical) urls.push(href);
      urls.push(attrs.get("xlink:href"));
    }
    if (urls.some((url) => url && isForeign(url))) hits.push(tag);
  }
  return hits;
}

/**
 * Whether *html* carries the hash-based CSP: a `<meta http-equiv="Content-Security-Policy">` (any case or quoting) in
 * its `<head>`, not in a comment, whose content has a `default-src` and a `script-src` with a sha256 hash source. A
 * substring match passed the text anywhere, and missed a single-quoted or unquoted spelling
 * (audit pack-argus-proof-9761bc9af7).
 *
 * @param {string} html @returns {boolean}
 */
export function hasCspMeta(html) {
  const head = /<head\b[^>]*>([\s\S]*?)<\/head\s*>/i.exec(html.replace(/<!--[\s\S]*?-->/g, ""))?.[1] ?? "";
  for (const [, rawName, rest] of head.matchAll(ANY_TAG)) {
    if (rawName.toLowerCase() !== "meta") continue;
    const attrs = attributes(rest);
    if ((attrs.get("http-equiv") ?? "").trim().toLowerCase() !== "content-security-policy") continue;
    const directives = new Map(
      (attrs.get("content") ?? "")
        .split(";")
        .map((d) => d.trim().split(/\s+/))
        .filter(([name]) => name)
        .map(([name, ...sources]) => [name.toLowerCase(), sources]),
    );
    if (directives.has("default-src") && (directives.get("script-src") ?? []).some((src) => src.startsWith("'sha256-")))
      return true;
  }
  return false;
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
    if (file.endsWith(".html") && !hasCspMeta(markup))
      problems.push(`${file} has no CSP <meta>`);
    // An SVG file fetches through <image>/<use> and its CSS as a page does.
    for (const tag of foreignLoads(markup)) problems.push(`${file} loads from another origin: ${tag.slice(0, 120)}`);
  }
  for (const file of files.filter((f) => f.endsWith(".css")))
    for (const url of foreignCss(readFileSync(file, "utf8")))
      problems.push(`${file} loads from another origin: ${url.slice(0, 120)}`);
  for (const file of files.filter((f) => !BINARY_FILE.test(f))) {
    const bytes = readFileSync(file);
    if (!bytes.includes(0)) problems.push(...textProblems(file, bytes.toString("utf8"), denylist));
  }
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
  const { problems, files, total } = (() => {
    try {
      return checkExport(process.argv[2] ?? "out", denylist);
    } catch (error) {
      console.error(`check-static: ${error.message}`);
      process.exit(1);
    }
  })();
  if (problems.length) {
    console.error(`check-static: ${problems.length} problem(s)\n  ${problems.join("\n  ")}`);
    process.exit(1);
  }
  const MiB = 1024 * 1024;
  console.log(
    `check-static: ${files.length} files, ${(total / MiB).toFixed(2)} MiB, pure static, CSP on every page, every tape image listed and present`,
  );
}
