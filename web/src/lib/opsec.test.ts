// The opsec gate's private deny-list comes from the environment (a CI secret). A build without it must refuse to run,
// not check against an empty list.
import { describe, expect, it } from "vitest";

import { denylistFromEnv, opsecHits } from "../../scripts/opsec.mjs";

describe("denylistFromEnv", () => {
  it("reads one term per line or comma", () => {
    expect(denylistFromEnv({ OPSEC_DENYLIST: "alpha, beta\ngamma\n" })).toEqual(["alpha", "beta", "gamma"]);
  });

  it("refuses to run when the deny-list is unset or holds no terms", () => {
    for (const env of [{}, { OPSEC_DENYLIST: "" }, { OPSEC_DENYLIST: " ,\n " }]) {
      expect(() => denylistFromEnv(env)).toThrow(/OPSEC_DENYLIST/);
    }
  });

  it("runs without one only when a local build opts out explicitly", () => {
    expect(denylistFromEnv({ OPSEC_NO_DENYLIST: "1" })).toEqual([]);
    expect(() => denylistFromEnv({ OPSEC_NO_DENYLIST: "0" })).toThrow(/OPSEC_DENYLIST/);
  });

  it("still matches its terms without echoing them", () => {
    const hits = opsecHits("one\nhas Alpha in it", denylistFromEnv({ OPSEC_DENYLIST: "alpha" }));
    expect(hits).toEqual([{ kind: "denylisted term", match: "(withheld)", line: 2 }]);
  });
});

describe("opsecHits denylist argument", () => {
  // audit pack-argus-proof-c0ae3932c8: a default [] let a caller that forgot the deny-list pass every private term.
  it("refuses to run without a deny-list", () => {
    const hits = opsecHits as unknown as (text: string, denylist?: unknown) => unknown;
    expect(() => hits("has alpha in it")).toThrow(/deny-list/);
    expect(() => hits("has alpha in it", "alpha")).toThrow(/deny-list/);
  });

  it("runs on an explicit empty deny-list", () => {
    expect(opsecHits("nothing here", [])).toEqual([]);
  });
});

describe("opsecHits blank terms", () => {
  it("refuses a blank term rather than spinning on it", () => {
    // The whitespace term first: it fails on code that doesn't refuse blanks, before "" can hang it.
    for (const blank of [" ", ""]) expect(() => opsecHits("some text", ["alpha", blank])).toThrow(TypeError);
  });
});

describe("opsecHits denylist line numbers", () => {
  // Lowercasing "İ" (U+0130) yields two code units, so indexes into the lowercased whole text drift past the original.
  it("reports the line a hit is on when an earlier character changes length when lowercased", () => {
    const text = `${"İ".repeat(40)} alpha\n${"x\n".repeat(50)}`;
    expect(opsecHits(text, ["alpha"])).toEqual([{ kind: "denylisted term", match: "(withheld)", line: 1 }]);
  });

  it("counts every occurrence, including one right after another", () => {
    expect(opsecHits("ALPHAalpha\nx alpha", ["alpha"]).map((h) => h.line)).toEqual([1, 1, 2]);
  });
});

describe("opsecHits address ranges", () => {
  const kinds = (text: string) => opsecHits(text, []).map((h) => h.kind);

  it("flags a CGNAT / Tailscale address in 100.64.0.0/10, and nothing either side of it", () => {
    for (const ip of ["100.64.0.1", "100.101.102.103", "100.127.255.254"])
      expect(kinds(`host ${ip} up`)).toEqual(["shared (CGNAT) IPv4 address"]);
    for (const ip of ["100.63.0.1", "100.128.0.1"]) expect(kinds(`host ${ip} up`)).toEqual([]);
  });

  it("flags the whole fe80::/10 link-local range, not only fe80", () => {
    for (const ip of ["fe80::1:2", "fe81::1:2", "febf::a:b"])
      expect(kinds(`via ${ip}`)).toEqual(["link-local or unique-local IPv6 address"]);
    expect(kinds("via fec0::1:2")).toEqual([]);
  });
});

describe("opsecHits IPv6 forms", () => {
  const found = (text: string) => opsecHits(text, []).map((h) => h.match);

  it.each([
    "fe80::",
    "fe80::/64",
    "fe80::%eth0",
    "fe80::1%eth0",
    "fd00::",
    "fd12:3456::/32",
    "fd12:3456:789a::/48",
    "fd12:3456:789a:1::1",
  ])("flags %s, whole", (ip) => {
    expect(found(`via ${ip} dev`)).toEqual([ip]);
    expect(found(`(${ip})`)).toEqual([ip]);
  });

  it("leaves text that only starts like one alone", () => {
    for (const text of ["fd12:34: error", "fdcc::before", "fade::", "2001:db8::"]) expect(found(text)).toEqual([]);
  });
});

describe("opsecHits home directories", () => {
  const kinds = (text: string) => opsecHits(text, []).map((h) => h.kind);

  it.each([
    ["a Unix home", "/home/alice/proof"],
    ["a macOS home", "/Users/alice/proof"],
    ["a Windows home with backslashes", "C:\\Users\\alice\\proof"],
    ["a Windows home with forward slashes", "C:/Users/alice/proof"],
    ["a lowercase Windows home", "c:\\users\\alice"],
    ["an uppercase Windows home", "C:\\USERS\\alice"],
    ["a mixed-case Windows home with forward slashes", "C:/UserS/alice"],
    ["a Windows share", "\\\\nas\\USERS\\alice"],
    ["a WSL share", "\\\\wsl$\\Ubuntu\\home\\alice"],
    ["a JSON-escaped Windows home", '{"p":"C:\\\\Users\\\\alice"}'],
    ["a tilde path", "~/proof"],
  ])("flags %s", (_, text) => {
    expect(kinds(`at ${text}`)).toEqual(["home directory path"]);
  });

  it("leaves a /users/ route alone", () => {
    for (const text of ["GET /users/42", "GET /USERS/42"]) expect(kinds(text)).toEqual([]);
  });
});
