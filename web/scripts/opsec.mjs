// The opsec gate for imported docs. It fails closed: a hit refuses the import,
// and nothing is redacted. Loopback (127.0.0.1, localhost) and the `.env`
// placeholders (<GPU_HOST>, <LAN_HOST>, ...) are fine; anything that names a
// real machine, a home directory or a person is not.

const PATTERNS = [
  ["private IPv4 address", /\b(?:10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])|192\.168)\.\d{1,3}\.\d{1,3}\b/g],
  // 100.64.0.0/10: carrier-grade NAT, and what Tailscale and other overlay VPNs give a home machine.
  ["shared (CGNAT) IPv4 address", /\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b/g],
  ["link-local IPv4 address", /\b169\.254\.\d{1,3}\.\d{1,3}\b/g],
  // fe80::/10 is fe80 to febf; fc00::/7 is fc and fd. An address may end in "::" (fe80::, fd00::/8), where \b can't
  // match, and carry a %zone and a /prefix.
  [
    "link-local or unique-local IPv6 address",
    /\b(?:fe[89ab][0-9a-f]|f[cd][0-9a-f]{2}):(?:[0-9a-f:]*:(?<=::)(?!\w)|[0-9a-f:]*:[0-9a-f:]+\b)(?:%[\w.-]+)?(?:\/\d{1,3}\b)?/gi,
  ],
  // Unix, macOS and Windows forms: /home/x, C:\Users\x, C:/Users/x, c:\users\x, \\wsl$\Ubuntu\home\x, ~/x, and the
  // doubled backslashes of a JSON or JS string. "Users" in any case only after a drive letter or a backslash (Windows
  // ignores case), so a /users/ route isn't one.
  [
    "home directory path",
    /(?:[A-Za-z]:)?[\\/]+(?:home|Users|root)[\\/]+[\w.-]+|(?:[A-Za-z]:[\\/]+|\\+)[Uu][Ss][Ee][Rr][Ss][\\/]+[\w.-]+|~[\\/]+[\w.-]+/g,
  ],
  ["server path", /\/(?:srv|mnt|media|var\/www)\/[\w.-]+/g],
  ["email address", /\b[\w.%+-]+@[\w-]+(?:\.[\w-]+)*\.[a-z]{2,}\b/gi],
];

/**
 * The private denylist, from the environment (a CI secret, never committed): one term per line or comma. It fails
 * closed: with no terms it throws, unless `OPSEC_NO_DENYLIST=1` opts out explicitly: a local build, or ci.yml on a
 * fork's or Dependabot's pull request, which gets no secrets.
 *
 * @param {Record<string, string | undefined>} [env]
 * @returns {string[]}
 */
export function denylistFromEnv(env = process.env) {
  const terms = (env.OPSEC_DENYLIST ?? "")
    .split(/[\n,]/)
    .map((term) => term.trim())
    .filter(Boolean);
  if (terms.length === 0 && env.OPSEC_NO_DENYLIST !== "1") {
    throw new Error(
      "the opsec gate refuses to run without its deny-list: set OPSEC_DENYLIST (for a local build only, " +
        "OPSEC_NO_DENYLIST=1 skips it)",
    );
  }
  return terms;
}

/**
 * Every hit in `text`, as `{ kind, match, line }`. The denylist is matched
 * case-insensitively and its hits never echo the term, so a CI log cannot
 * leak what the secret holds. It is required, never defaulted: a caller that
 * forgot it would pass every private term. Pass `denylistFromEnv()`, which
 * fails closed, or an explicit `[]` (audit pack-argus-proof-c0ae3932c8). A blank term throws too: it names nothing,
 * and searching for "" never advances (audit pack-argus-proof-ba530f0d6a).
 *
 * @param {string} text @param {string[]} denylist
 */
export function opsecHits(text, denylist) {
  if (!Array.isArray(denylist)) throw new TypeError("opsecHits needs the deny-list: pass denylistFromEnv(), or [] explicitly");
  if (denylist.some((term) => !term.trim())) throw new TypeError("opsecHits: the deny-list has a blank term");
  const hits = [];
  const lineOf = (index) => text.slice(0, index).split("\n").length;
  for (const [kind, pattern] of PATTERNS) {
    for (const found of text.matchAll(pattern)) hits.push({ kind, match: found[0], line: lineOf(found.index) });
  }
  // Lowercased line by line: lowercasing can change a string's length (U+0130 becomes two code units), so an index
  // into text.toLowerCase() is not an index into text, and the line it maps to drifts. A term never spans lines.
  const lines = text.split("\n").map((line) => line.toLowerCase());
  for (const term of denylist) {
    const needle = term.toLowerCase();
    lines.forEach((line, i) => {
      for (let index = line.indexOf(needle); index >= 0; index = line.indexOf(needle, index + needle.length)) {
        hits.push({ kind: "denylisted term", match: "(withheld)", line: i + 1 });
      }
    });
  }
  return hits.sort((a, b) => a.line - b.line);
}
