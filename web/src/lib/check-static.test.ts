// scripts/check-static.mjs is the last gate before the hosted demo is published. Each case builds a small export and
// runs the script on it as `npm run build` does: a cross-origin load or a private path it lets through ships.
import { spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import { describe, expect, it } from "vitest";

const SCRIPT = fileURLToPath(new URL("../../scripts/check-static.mjs", import.meta.url));
const POLICY = "default-src 'self'; script-src 'self' 'sha256-AAAA'";
const CSP = `<meta http-equiv="Content-Security-Policy" content="${POLICY}"/>`;

/** Runs the check over a minimal export (one page holding *body*, _headers, an empty tape) plus *extra* files. */
function check(
  body = "",
  extra: Record<string, string | Buffer> = {},
  after?: (out: string) => void,
): { ok: boolean; output: string } {
  const out = mkdtempSync(join(tmpdir(), "proof-export-"));
  const files: Record<string, string> = {
    "index.html": `<html><head>${CSP}</head><body>${body}</body></html>`,
    _headers: "",
    "tape/tape.json": JSON.stringify({ variants: [], refs: [], train: [], token_probe: [] }),
    ...extra,
  };
  for (const [name, text] of Object.entries(files)) {
    mkdirSync(dirname(join(out, name)), { recursive: true });
    writeFileSync(join(out, name), text);
  }
  after?.(out);
  const run = spawnSync(process.execPath, [SCRIPT, out], {
    env: { ...process.env, OPSEC_DENYLIST: "", OPSEC_NO_DENYLIST: "1" },
    encoding: "utf8",
    timeout: 15_000,
  });
  return { ok: run.status === 0, output: run.stdout + run.stderr };
}

describe("check-static", () => {
  it("passes a clean export", () => {
    expect(check('<img src="/tape/a.webp" srcset="/a.webp 1x, /b.webp 2x">')).toMatchObject({ ok: true });
  });

  it("refuses a symlink in the export", () => {
    // audit pack-argus-proof-6045622f95: Dirent.isFile() is false for a symlink, so the scan never saw it.
    const outside = mkdtempSync(join(tmpdir(), "proof-secret-"));
    writeFileSync(join(outside, "secret.txt"), "not in the export");
    const result = check("", {}, (out) => symlinkSync(join(outside, "secret.txt"), join(out, "linked.txt")));
    expect(result.ok).toBe(false);
    expect(result.output).toMatch(/symlink/);
  });

  it.each([
    ["a later srcset candidate", '<img src="/a.webp" srcset="/a.webp 1x, https://cdn.example/b.webp 2x">'],
    ["a single-quoted src", "<img src='https://cdn.example/a.webp'>"],
    ["an unquoted src", "<img src=https://cdn.example/a.webp>"],
    ["a quoted '>' before the src", '<img alt="a>b" src="https://cdn.example/a.webp">'],
    ["a video poster", '<video poster="https://cdn.example/a.webp"></video>'],
    ["an audio src", '<audio src="//cdn.example/a.mp3"></audio>'],
    ["an object's data", '<object data="https://cdn.example/a.svg"></object>'],
    ["an embed src", '<embed src="https://cdn.example/a.svg">'],
    ["a track src", '<track src="https://cdn.example/a.vtt">'],
    ["a style attribute", '<div style="background:url(&quot;https://cdn.example/a.webp&quot;)"></div>'],
    ["a <style> block", "<style>@import 'https://cdn.example/a.css';</style>"],
    // URLs a browser normalises into another origin (audit pack-argus-proof-406f345f13)
    ["a backslash after the slash", '<script src="/\\cdn.example/a.js"></script>'],
    ["a tab inside the slashes", '<script src="/\t/cdn.example/a.js"></script>'],
    ["a newline inside the slashes", '<img src="/\n/cdn.example/a.webp">'],
    ["two backslashes", '<link rel="stylesheet" href="\\\\cdn.example/a.css">'],
    ["slashes spelled as character references", '<img src="&#47;&#x2F;cdn.example/a.webp">'],
    ["a style backslash URL", '<div style="background:url(/\\cdn.example/a.webp)"></div>'],
    // more tags that load or redirect (audit pack-argus-proof-ca9e95b3e8)
    ["an SVG <use> xlink:href", '<svg><use xlink:href="//cdn.example/s.svg#i"/></svg>'],
    ["a same-origin <base>, which still moves every relative URL", '<base href="/elsewhere/">'],
    ["a <frame>", '<frame src="https://cdn.example/">'],
    ["a meta refresh", '<meta http-equiv="refresh" content="0;url=https://cdn.example/">'],
    ["a preload imagesrcset", '<link rel="preload" as="image" imagesrcset="/a.webp 1x, https://cdn.example/b.webp 2x">'],
    ["a background attribute", '<table background="https://cdn.example/a.webp"></table>'],
    ["the site's own origin outside the canonical link", '<img src="https://proof.dragonhound.dev/a.webp">'],
    ["an inline SVG <image href>", '<svg><image href="https://cdn.example/a.webp"/></svg>'],
    ["an inline SVG <image xlink:href>", '<svg><image xlink:href="//cdn.example/a.webp"/></svg>'],
    ["an SVG <use href>", '<svg><use href="https://cdn.example/sprite.svg#a"/></svg>'],
    ["an SVG <feImage href>", '<svg><filter><feImage href="https://cdn.example/a.webp"/></filter></svg>'],
    ["an <input type=image>", '<input type="image" src="https://cdn.example/go.webp">'],
    ["a <base> that sends relative loads elsewhere", '<base href="https://cdn.example/">'],
    ["a src spelled with numeric entities", '<script src="&#47;&#47;cdn.example/a.js"></script>'],
    ["a src spelled with a hex entity and no semicolon", '<script src="https&#x3a//cdn.example/a.js"></script>'],
    ["a src spelled with named entities", '<img src="https&colon;&sol;&sol;cdn.example/a.webp">'],
    ["a src with a tab the URL parser drops", '<img src="/&Tab;/cdn.example/a.webp">'],
    ["a protocol-relative src with backslashes", '<img src="\\\\cdn.example/a.webp">'],
    ["a foreign src repeated before a local one", '<img src="https://cdn.example/a.webp" src="/a.webp">'],
  ])("refuses a cross-origin load in %s", (_, tag) => {
    const { ok, output } = check(tag);
    expect(ok).toBe(false);
    expect(output).toContain("loads from another origin");
  });

  it.each([
    ["an image", '<iframe srcdoc="&lt;img src=https://cdn.example/x&gt;"></iframe>'],
    ["a style attribute", "<iframe srcdoc='<div style=\"background:url(//cdn.example/a.webp)\"></div>'></iframe>"],
    ["a nested srcdoc", '<iframe srcdoc="&lt;iframe srcdoc=&apos;&lt;script src=//cdn.example/a.js&gt;&lt;/script&gt;&apos;&gt;"></iframe>'],
  ])("refuses an <iframe srcdoc> document that loads from another origin through %s", (_, tag) => {
    // audit pack-argus-proof-0fde5993d8
    const { ok, output } = check(tag);
    expect(ok).toBe(false);
    expect(output).toContain("loads from another origin");
  });

  it("passes an <iframe srcdoc> that loads only from its own origin", () => {
    expect(check('<iframe srcdoc="&lt;img src=/tape/a.webp&gt;"></iframe>')).toMatchObject({ ok: true });
  });

  it("passes same-origin references in the newly checked tags, and links to follow", () => {
    const body =
      '<svg><use href="#icon"/><image href="/a.webp"/></svg><input type="image" src="/go.webp">' +
      '<meta http-equiv="refresh" content="30"><a href="https://github.com/smk762/argus-proof">source</a>';
    expect(check(body)).toMatchObject({ ok: true });
  });

  it("keeps the first of a repeated attribute, as the browser does", () => {
    expect(check('<img src="/a.webp" src="https://cdn.example/a.webp">')).toMatchObject({ ok: true });
  });

  it("passes local SVG references and an encoded '&' in a local URL", () => {
    expect(check('<svg><use href="#icon"/><image href="/tape/a.webp"/></svg><img src="/a.webp?x=1&amp;y=2">')).toMatchObject({
      ok: true,
    });
  });

  it.each([
    ["an <image href>", '<svg xmlns="http://www.w3.org/2000/svg"><image href="https://cdn.example/a.webp"/></svg>'],
    ["a <style> url()", '<svg xmlns="http://www.w3.org/2000/svg"><style>a{fill:url(https://cdn.example/a.svg#g)}</style></svg>'],
  ])("refuses a standalone SVG file that loads from another origin through %s", (_, svg) => {
    const { ok, output } = check("", { "icon.svg": svg });
    expect(ok).toBe(false);
    expect(output).toContain("icon.svg loads from another origin");
  });

  it("passes a standalone SVG file whose only absolute URL is its namespace", () => {
    expect(check("", { "icon.svg": '<svg xmlns="http://www.w3.org/2000/svg"><use href="#a"/></svg>' })).toMatchObject({
      ok: true,
    });
  });

  it("allows this site's canonical link whatever the attribute order, and no other origin's", () => {
    expect(check('<link href="https://proof.dragonhound.dev/" rel="canonical"/>')).toMatchObject({ ok: true });
    expect(check('<link rel="canonical" href="https://proof.dragonhound.dev/"/>')).toMatchObject({ ok: true });
    expect(check('<link rel="canonical" href="https://elsewhere.example/"/>')).toMatchObject({ ok: false });
  });

  it.each([
    ["a url()", "body{background:url(https://cdn.example/a.webp)}"],
    ["a quoted url()", 'body{background:url( "//cdn.example/a.webp" )}'],
    ["an @import", '@import "https://cdn.example/a.css";'],
  ])("refuses a stylesheet that loads from another origin through %s", (_, css) => {
    const { ok, output } = check("", { "_next/static/css/app.css": css });
    expect(ok).toBe(false);
    expect(output).toContain("app.css loads from another origin");
  });

  it("passes CSS that loads only from its own origin or inline data", () => {
    const css = 'a{background:url(/a.webp)}b{background:url("data:image/png;base64,AA==")}@import "/b.css";';
    expect(check('<div style="background:url(/a.webp)"></div>', { "a.css": css })).toMatchObject({ ok: true });
  });

  it.each([
    ["a JS chunk", "_next/static/chunks/page.js", 'const p="/home/someone/proof";'],
    ["an RSC payload", "index.txt", "0:recorded on 192.168.1.20"],
    ["a stylesheet", "_next/static/css/app.css", "/* by someone@example.com */"],
    ["a JSON file", "data.json", '{"path":"/models/sdxl.safetensors"}'],
  ])("scans %s, not only pages and the tape", (_, name, text) => {
    const { ok, output } = check("", { [name]: text });
    expect(ok).toBe(false);
    expect(output).toContain(name);
  });

  it.each([
    ["only in a comment", `<html><head><!-- ${CSP} --></head><body></body></html>`],
    ["only in the body", `<html><head></head><body>${CSP}</body></html>`],
    ["as text, not a tag", '<html><head><title>http-equiv="Content-Security-Policy"</title></head><body></body></html>'],
    ["without a hashed script-src", `<html><head><meta http-equiv="Content-Security-Policy" content="default-src 'self'"/></head></html>`],
  ])("refuses a page whose CSP <meta> is %s", (_, page) => {
    const { ok, output } = check("", { "other.html": page });
    expect(ok).toBe(false);
    expect(output).toContain("other.html has no CSP <meta>");
  });

  it("reads a CSP <meta> whatever its quoting or case", () => {
    const page = `<html><head><META HTTP-EQUIV='content-security-policy' content="${POLICY}"></head></html>`;
    expect(check("", { "other.html": page })).toMatchObject({ ok: true });
    const unquoted = `<html><head><meta http-equiv=Content-Security-Policy content="${POLICY}"></head></html>`;
    expect(check("", { "other.html": unquoted })).toMatchObject({ ok: true });
  });

  it.each([
    ["an image-set() string", 'body{background-image:image-set("https://cdn.example/a.webp" 1x)}'],
    ["a -webkit-image-set() string", "body{background-image:-webkit-image-set('//cdn.example/a.webp' 1x)}"],
    ["a src() string", '@font-face{font-family:x;src:src("https://cdn.example/a.woff2")}'],
  ])("refuses a stylesheet that loads from another origin through %s", (_, css) => {
    const { ok, output } = check("", { "_next/static/css/app.css": css });
    expect(ok).toBe(false);
    expect(output).toContain("app.css loads from another origin");
  });

  it("passes CSS strings that are not foreign URLs", () => {
    const css = 'a::before{content:"→ / x"}b{font-family:"Inter"}c{background-image:image-set("/a.webp" 1x)}';
    expect(check("", { "a.css": css })).toMatchObject({ ok: true });
  });

  it.each([
    ["a single-quoted JS string", "_next/static/chunks/a.js", "const p='/models/sdxl.safetensors';"],
    ["a template literal", "_next/static/chunks/b.js", "const p=`/data/runs/${id}`;"],
    ["the middle of a message", "data.json", '{"error":"failed to open /data/runs/x.png"}'],
    ["a file:// URL", "index.txt", "0:file:///mnt/runs/a.png"],
  ])("refuses a container path in %s", (_, name, text) => {
    const { ok, output } = check("", { [name]: text });
    expect(ok).toBe(false);
    expect(output).toContain(`${name} carries a container path`);
  });

  it("passes a URL whose path happens to start with a container root", () => {
    expect(check("", { "data.json": '{"u":"https://example.org/data/x","v":"/api/models/"}' })).toMatchObject({ ok: true });
  });

  it.each([
    ["an extensionless file", "_redirects", "/old /home/someone/x 301"],
    ["a .csv", "export.csv", "seed,host\n1,192.168.1.20"],
    ["a .ts", "src.ts", 'const p = "/home/someone/proof";'],
    ["a .htm page", "old.htm", "<p>someone@example.com</p>"],
  ])("scans %s, whatever its extension", (_, name, text) => {
    const { ok, output } = check("", { [name]: text });
    expect(ok).toBe(false);
    expect(output).toContain(name);
  });

  it("skips a file with a NUL byte as binary", () => {
    expect(check("", { "blob.bin": Buffer.from("\0/home/someone/x") })).toMatchObject({ ok: true });
  });

  it("finishes on an unterminated tag full of quotes", { timeout: 30_000 }, () => {
    const page = `<html><head>${CSP}</head><body><x${' "a"'.repeat(40)}`;
    expect(check("", { "other.html": page })).toMatchObject({ ok: true });
  });
});
