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
