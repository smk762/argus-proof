// scripts/crawl-files.mjs writes the hosted demo's robots.txt and sitemap.xml from the exported pages.
import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

const SCRIPT = fileURLToPath(new URL("../../scripts/crawl-files.mjs", import.meta.url));
const canonical = (url: string) => `<head><link rel="canonical" href="${url}"/></head>`;

let out: string;
beforeEach(() => {
  out = mkdtempSync(join(tmpdir(), "crawl-files-"));
});
afterEach(() => rmSync(out, { recursive: true, force: true }));

function run(pages: Record<string, string>) {
  for (const [name, html] of Object.entries(pages)) {
    mkdirSync(dirname(join(out, name)), { recursive: true });
    writeFileSync(join(out, name), html);
  }
  execFileSync(process.execPath, [SCRIPT, out], { stdio: "pipe" });
}

describe("crawl-files", () => {
  it("lists every page by its canonical link, without the 404 or a noindex page", () => {
    run({
      "index.html": canonical("https://demo.example/"),
      "docs/index.html": canonical("https://demo.example/docs/"),
      "404.html": "<head><title>Not found</title></head>",
      "hidden/index.html": `<meta name="robots" content="noindex"/>${canonical("https://demo.example/hidden/")}`,
    });
    const locs = [...readFileSync(join(out, "sitemap.xml"), "utf8").matchAll(/<loc>([^<]+)<\/loc>/g)].map((m) => m[1]);
    expect(locs).toEqual(["https://demo.example/", "https://demo.example/docs/"]);
    expect(readFileSync(join(out, "robots.txt"), "utf8")).toBe(
      "User-agent: *\nAllow: /\n\nSitemap: https://demo.example/sitemap.xml\n",
    );
  });

  it("writes neither file for a build with no site URL", () => {
    run({ "index.html": "<head></head>" });
    expect(existsSync(join(out, "robots.txt"))).toBe(false);
    expect(existsSync(join(out, "sitemap.xml"))).toBe(false);
  });

  it("refuses canonical links on two sites", () => {
    expect(() =>
      run({ "index.html": canonical("https://demo.example/"), "a/index.html": canonical("https://other.example/a/") }),
    ).toThrow();
  });
});
