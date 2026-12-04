// scripts/check-static.mjs is the last gate before the hosted demo is published. Each case builds a small export and
// runs the script on it as `npm run build` does: a cross-origin load or a private path it lets through ships.
import { spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import { describe, expect, it } from "vitest";

const SCRIPT = fileURLToPath(new URL("../../scripts/check-static.mjs", import.meta.url));
const CSP = '<meta http-equiv="Content-Security-Policy" content="default-src \'self\'"/>';

/** Runs the check over a minimal export (one page holding *body*, _headers, an empty tape) plus *extra* files. */
function check(body = "", extra: Record<string, string> = {}): { ok: boolean; output: string } {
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
  const run = spawnSync(process.execPath, [SCRIPT, out], {
    env: { ...process.env, OPSEC_DENYLIST: "", OPSEC_NO_DENYLIST: "1" },
    encoding: "utf8",
  });
  return { ok: run.status === 0, output: run.stdout + run.stderr };
}

describe("check-static", () => {
  it("passes a clean export", () => {
    expect(check('<img src="/tape/a.webp" srcset="/a.webp 1x, /b.webp 2x">')).toMatchObject({ ok: true });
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
  ])("refuses a cross-origin load in %s", (_, tag) => {
    const { ok, output } = check(tag);
    expect(ok).toBe(false);
    expect(output).toContain("loads from another origin");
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
});
