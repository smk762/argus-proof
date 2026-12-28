// Post-build check for the hosted demo (`make pages`): the export is pure static files, and it publishes nothing it
// must not.
//
//   - every page (.html in any case) carries the hash-based CSP <meta> (a real <meta> in its <head>, with a hashed
//     script-src, a default-src of only 'self' / 'none', and no fetch directive open to any host or scheme), and
//     _headers is there for the host. Script bodies aren't parsed for fetch()/import(): the CSP's connect-src (or
//     default-src) is what keeps them on this origin, so the check holds the CSP to that
//   - no page or SVG file loads anything from another origin: no src, href (but a link's), srcset, poster, data or background
//     attribute on any tag (SVG's <image>/<use>, <input type=image> and <frame> included) to anywhere else, no form
//     action or formaction that submits to one, no <meta http-equiv=refresh> to one, no <base>, and no CSS url(),
//     @import or absolute URL string (image-set(), src()) to one, CSS escapes and comments read as the browser reads
//     them, in a stylesheet, a <style> block or a style attribute, nor in an <iframe srcdoc> document
//   - no page has a style attribute or a <style> block its own CSP blocks (style-src 'self' with no 'unsafe-inline'):
//     the browser drops it silently, so the page renders without it. The grid's style="--cols:8" collapsed the
//     evaluation grid into one column this way (#233)
//   - the tape is in the export, every image it lists is there, and there is no image under tape/ it doesn't list
//   - every tape image is a WebP by its bytes (RIFF....WEBP), not only its name, and carries no EXIF or XMP chunk (the
//     text scan skips images, so metadata is refused here rather than read)
//   - the tape carries no never-run metric (preference) and no path from the recording host or container
//   - no home or server path, private address or email address in any text file of the export: every file that isn't
//     a known binary format (images, fonts, media) by its extension, whatever else it is, NUL bytes included
//   - the whole export stays small (Cloudflare Pages caps a file at 25 MiB; this site aims under 40 MB in all)
//
//   node scripts/check-static.mjs [outDir]   (run by `npm run build`)
import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { join, relative, resolve } from "node:path";
import { pathToFileURL } from "node:url";

import { denylistFromEnv, opsecFindings } from "@dragonhound/argus-cortex/opsec";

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
// One CSS escape: a backslash and 1-6 hex digits with one optional whitespace after them, or a backslash and any other
// character. A string or url() may hold them, and the browser decodes them before it fetches.
const CSS_ESCAPE = String.raw`\\(?:[\da-f]{1,6}[ \t\n\r\f]?|[\s\S])`;
// A string ends at its quote; a raw newline ends it too, as a bad string the browser drops.
const DQ = String.raw`"((?:[^"\\\n\r\f]|${CSS_ESCAPE})*)"`;
const SQ = String.raw`'((?:[^'\\\n\r\f]|${CSS_ESCAPE})*)'`;
// CSS that fetches: url(...) and @import "..." / @import url(...), whatever the quoting.
const CSS_URL = new RegExp(
  String.raw`url\(\s*(?:${DQ}|${SQ}|((?:[^)\s"'\\]|${CSS_ESCAPE})*))\s*\)|@import\s*(?:${DQ}|${SQ})`,
  "gi",
);
// Any CSS string that is an absolute or protocol-relative URL: image-set("…" 1x), src("…") and any other function
// that fetches a bare string (audit pack-argus-proof-67dc9c8267). A relative one stays on the page's origin.
const CSS_STRING = new RegExp(`${DQ}|${SQ}`, "g");
// What the CSS reader walks: a string (kept as it is), a comment (dropped, so a quote inside one can't pair with a real
// string's), or an escape outside a string (an escaped letter in `\75rl(` or `@\69mport` still names the function).
const CSS_TOKEN = new RegExp(String.raw`"(?:[^"\\\n\r\f]|${CSS_ESCAPE})*"?|'(?:[^'\\\n\r\f]|${CSS_ESCAPE})*'?|/\*[\s\S]*?(?:\*/|$)|${CSS_ESCAPE}`, "gi");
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
// Attributes that fetch, on any tag. href is one too, except on the tags where it is a link to follow. A form's action
// and a button's formaction send what a visitor typed there, which is as much a cross-origin request
// (audit pack-argus-proof-ecba4a7e8b).
const URL_ATTRS = ["src", "poster", "background", "action", "formaction"];
const SRCSET_ATTRS = ["srcset", "imagesrcset"];
const LINK_TAGS = new Set(["a", "area"]);
// A recording-container root wherever a path starts: after a quote, a backtick, whitespace, "=", "(", ":" or at the
// start of a line, not only after a double quote (audit pack-argus-proof-59ab9b29bc). Not after a letter, digit, ".",
// "-" or "~", so a URL path such as https://host/data/x isn't one.
const CONTAINER_PATH = /(?<![\w.~-])\/(?:data|models|srv|mnt)\//m;
// Formats that are binary, so the text scan skips them. Every other file is scanned, whatever its extension (or none:
// _headers, _redirects) or bytes (audit pack-argus-proof-643261822c, -35e9dcc052).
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

/** *value* with its CSS escapes decoded as the browser does (audit pack-argus-proof-0faf919fad, -f854abbe1e). */
export function decodeCssEscapes(value) {
  return value.replace(/\\(?:([\da-f]{1,6})[ \t\n\r\f]?|([\s\S]))/gi, (_, hex, char) => {
    if (hex === undefined) return char === "\n" ? "" : char; // an escaped newline continues a string
    const code = parseInt(hex, 16);
    return code === 0 || code > 0x10ffff || (code >= 0xd800 && code <= 0xdfff) ? "\ufffd" : String.fromCodePoint(code);
  });
}

/** *css* with its comments dropped and every escape outside a string that spells a name character decoded. */
const readableCss = (css) =>
  css.replace(CSS_TOKEN, (token) => {
    if (token.startsWith("/*")) return " ";
    if (token.startsWith("\\")) {
      const char = decodeCssEscapes(token);
      return /^[\w-]$|^[^\x00-\x7f]$/u.test(char) ? char : token;
    }
    return token;
  });

/** The URL a `<meta http-equiv=refresh>` content sends the page to, or "" if none. */
const refreshUrl = (content) => /^\s*[\d.]*\s*[;,]?\s*(?:url\s*=\s*)?["']?([^"']*)/i.exec(content)?.[1] ?? "";

/**
 * The URLs in *css* that point at another origin: every `url(...)`, `@import` and absolute URL string.
 *
 * @param {string} css @returns {string[]}
 */
export function foreignCss(css) {
  const hits = [];
  const readable = readableCss(css);
  for (const m of readable.matchAll(CSS_URL)) {
    const url = decodeCssEscapes(m.slice(1).find((v) => v !== undefined) ?? "");
    if (isForeign(url)) hits.push(m[0]);
  }
  for (const m of readable.matchAll(CSS_STRING)) {
    const value = decodeCssEscapes(m[1] ?? m[2]);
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
      // Only a link that is a canonical and nothing else: rel="canonical stylesheet" fetches the href
      // (audit pack-argus-proof-8b90fd89a3).
      const ownCanonical =
        name === "link" && rel.filter(Boolean).every((token) => token === "canonical") && rel.includes("canonical") &&
        href?.startsWith(OWN_ORIGIN);
      if (!ownCanonical) urls.push(href);
      urls.push(attrs.get("xlink:href"));
    }
    if (urls.some((url) => url && isForeign(url))) hits.push(tag);
  }
  return hits;
}

// Sources that let a directive fetch from any host: `*` or a wildcard host, with or without a scheme, port or path
// (`https://*`, `*:443`; audit pack-argus-proof-a5566368ab), or a bare network scheme.
const OPEN_SOURCE = /^(?:(?:[a-z][a-z\d+.-]*:\/\/)?\*(?:[.:/].*)?|(?:https?|wss?|ftp):)$/i;
// Every fetch directive, including the element and attribute overrides. `script-src-elem` and `style-src-attr` do not
// end in "-src", but they replace `script-src` / `style-src` for the elements they cover (audit pack-argus-proof-ecfb4c3a5e).
const FETCH_DIRECTIVE = /-src(?:-elem|-attr)?$/;
// Directives whose sources may only be the page's own origin (and local data for images): default-src is what every
// unset fetch directive falls back to, connect-src is what a script's fetch()/XHR/WebSocket is held to, and img-src
// covers new Image().src (audit pack-argus-proof-65afffbd62).
const SELF_ONLY = { "default-src": ["'self'", "'none'"], "connect-src": ["'self'", "'none'"], "img-src": ["'self'", "'none'", "data:", "blob:"] };

/** Whether a CSP's *directives* keep every fetch on this origin (bar the named hosts script-src lists). */
function restrictive(directives) {
  for (const [name, allowed] of Object.entries(SELF_ONLY)) {
    const sources = directives.get(name);
    if (sources && !sources.every((src) => allowed.includes(src.toLowerCase()))) return false;
  }
  for (const [name, sources] of directives)
    if (FETCH_DIRECTIVE.test(name) && sources.some((src) => OPEN_SOURCE.test(src))) return false;
  return true;
}

/**
 * Whether *html* carries the hash-based CSP: a `<meta http-equiv="Content-Security-Policy">` (any case or quoting) in
 * its `<head>`, not in a comment, whose content has a `default-src` of only 'self' / 'none', a `script-src` with a sha256
 * hash source, a connect-src and img-src (where set) on this origin only, and no fetch directive open to any host. A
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
    const directives = directiveMap(attrs.get("content") ?? "");
    if (
      directives.has("default-src") &&
      (directives.get("script-src") ?? []).some((src) => src.startsWith("'sha256-")) &&
      restrictive(directives)
    )
      return true;
  }
  return false;
}

/** CSP directives by name. A browser keeps the first occurrence of a repeated name and ignores the rest. */
function directiveMap(content) {
  const map = new Map();
  for (const part of content.split(";")) {
    const [name, ...sources] = part.trim().split(/\s+/);
    if (!name) continue;
    const key = name.toLowerCase();
    if (!map.has(key)) map.set(key, sources);
  }
  return map;
}

/** The directives of the first CSP `<meta>` in *html*'s `<head>` (names lower-cased), or null when it has none. */
function cspDirectives(html) {
  const head = /<head\b[^>]*>([\s\S]*?)<\/head\s*>/i.exec(html.replace(/<!--[\s\S]*?-->/g, ""))?.[1] ?? "";
  for (const [, rawName, rest] of head.matchAll(ANY_TAG)) {
    if (rawName.toLowerCase() !== "meta") continue;
    const attrs = attributes(rest);
    if ((attrs.get("http-equiv") ?? "").trim().toLowerCase() !== "content-security-policy") continue;
    return directiveMap(attrs.get("content") ?? "");
  }
  return null;
}

/** Whether *sources* let inline styles apply: 'unsafe-inline', and no hash or nonce (with one, a browser ignores it). */
const inlineAllowed = (sources) =>
  sources.some((src) => src.toLowerCase() === "'unsafe-inline'") &&
  !sources.some((src) => /^'(?:sha(?:256|384|512)|nonce)-/i.test(src));

/**
 * The style attributes and `<style>` blocks in *html* that its own CSP blocks, as tag snippets. A browser drops them
 * without a visible error, so the page renders without that styling. Attributes follow `style-src-attr`, blocks
 * `style-src-elem`, each falling back to `style-src`, then `default-src`; a page with no CSP blocks nothing. Hash
 * sources for a block aren't matched: scripts/csp.mjs hashes no styles.
 *
 * @param {string} html @returns {string[]}
 */
export function blockedStyles(html) {
  const directives = cspDirectives(html);
  if (!directives) return [];
  const effective = (name) => directives.get(name) ?? directives.get("style-src") ?? directives.get("default-src") ?? [];
  const markup = html.replace(/<!--[\s\S]*?-->/g, "");
  const hits = [];
  if (!inlineAllowed(effective("style-src-attr")))
    for (const [tag, , rest] of markup.matchAll(ANY_TAG)) if ((attributes(rest).get("style") ?? "").trim()) hits.push(tag);
  if (!inlineAllowed(effective("style-src-elem")))
    for (const [block, css] of markup.matchAll(STYLE_BLOCK)) if (css.trim()) hits.push(block);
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
  for (const hit of opsecFindings(text, denylist, { refuseTilde: true, userAtHost: false })) problems.push(`${file}:${hit.line}: ${hit.rule} (${hit.match})`);
  return problems;
}

/**
 * Why *bytes*, a tape image, is not a plain WebP: its name or its RIFF....WEBP header says otherwise, or it carries an
 * EXIF or XMP chunk, metadata the text scan never reads (audit pack-argus-proof-86f5da62c7).
 *
 * @param {string} rel @param {Buffer} bytes @returns {string[]}
 */
export function webpProblems(rel, bytes) {
  const isWebp =
    rel.toLowerCase().endsWith(".webp") &&
    bytes.length >= 12 &&
    bytes.toString("latin1", 0, 4) === "RIFF" &&
    bytes.toString("latin1", 8, 12) === "WEBP";
  if (!isWebp) return [`${rel} is not WebP`];
  for (let at = 12; at + 8 <= bytes.length; at += 8 + bytes.readUInt32LE(at + 4) + (bytes.readUInt32LE(at + 4) & 1)) {
    const chunk = bytes.toString("latin1", at, at + 4);
    if (chunk === "EXIF" || chunk === "XMP ") return [`${rel} carries ${chunk.trim()} metadata`];
  }
  return [];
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
    if (/\.html$/i.test(file) && !hasCspMeta(markup))
      problems.push(`${file} has no CSP <meta>`);
    if (/\.html$/i.test(file))
      for (const tag of blockedStyles(markup))
        problems.push(`${file} has inline styling its CSP blocks, so it never applies: ${tag.slice(0, 120)}`);
    // An SVG file fetches through <image>/<use> and its CSS as a page does.
    for (const tag of foreignLoads(markup)) problems.push(`${file} loads from another origin: ${tag.slice(0, 120)}`);
  }
  for (const file of files.filter((f) => /\.css$/i.test(f)))
    for (const url of foreignCss(readFileSync(file, "utf8")))
      problems.push(`${file} loads from another origin: ${url.slice(0, 120)}`);
  // Every file not binary by its extension, NUL bytes or not: a NUL byte must not hide a page or payload from the scan
  // (audit pack-argus-proof-35e9dcc052).
  for (const file of files.filter((f) => !BINARY_FILE.test(f)))
    problems.push(...textProblems(file, readFileSync(file).toString("utf8"), denylist));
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
      else if (rel !== "tape.json") problems.push(...webpProblems(`tape/${rel}`, readFileSync(path)));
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
    denylist = denylistFromEnv(process.env);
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
