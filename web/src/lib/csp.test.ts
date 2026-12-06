// scripts/csp.mjs gives every exported page its CSP. If it doesn't recognise itself as the script being run, it
// exits 0 having written nothing, and the pages ship without a CSP.
import { execFileSync } from "node:child_process";
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

import { describe, expect, it } from "vitest";

const SCRIPTS = fileURLToPath(new URL("../../scripts/", import.meta.url));
const PAGE = '<html><head><meta charset="utf-8"/></head><body><script>1</script></body></html>';

describe("csp.mjs", () => {
  /** Copies the script into a directory whose path needs URL encoding, and runs it there. */
  function runCsp(env: Record<string, string> = {}): string {
    const dir = mkdtempSync(join(tmpdir(), "proof csp é-"));
    copyFileSync(join(SCRIPTS, "csp.mjs"), join(dir, "csp.mjs"));
    const out = join(dir, "out");
    mkdirSync(out);
    // nosemgrep: javascript.lang.security.audit.unknown-value-with-script-tag.unknown-value-with-script-tag - a temp dir this test made, and the constant PAGE
    writeFileSync(join(out, "index.html"), PAGE);
    execFileSync(process.execPath, [join(dir, "csp.mjs"), out], { env: { ...process.env, ...env } });
    return out;
  }

  it("runs from a path with a space or a non-ASCII character", () => {
    const out = runCsp();
    expect(readFileSync(join(out, "index.html"), "utf8")).toContain('http-equiv="Content-Security-Policy"');
    expect(readFileSync(join(out, "_headers"), "utf8")).toContain("/_next/static/*");
  });

  it("prefixes the theme script, the Trusted Types policy and the cache rule with NEXT_PUBLIC_BASE_PATH", () => {
    const out = runCsp({ NEXT_PUBLIC_BASE_PATH: "/demo/" });
    const html = readFileSync(join(out, "index.html"), "utf8");
    expect(html).toContain('<script src="/demo/dh-theme.js">');
    expect(html).toContain('"/demo/_next/static/"');
    expect(readFileSync(join(out, "_headers"), "utf8")).toContain("\n/demo/_next/static/*\n");
  });
});
