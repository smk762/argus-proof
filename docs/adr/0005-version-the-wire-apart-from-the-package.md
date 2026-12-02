---
status: proposed
date: 2026-07-08
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [wire, schema, compatibility, versioning]
---

# 0005. Version the wire apart from the package, and hold the version to a recorded shape

## Context and problem

Proof's `RunManifest`, `EvalReport` and `RejectArchive` are read and written by the rest of the suite, so they need a
contract that a consumer can check before it parses. #1 asked for one "mirroring the `MANIFEST_VERSION` discipline
argus-curator/argus-forge already use": a `PROOF_VERSION` constant, a major-version check that refuses an
incompatible major, and committed JSON schemas checked in CI (#1, #15). The package itself is versioned from git tags
by `hatch-vcs` (`pyproject.toml`, `[tool.hatch.version] source = "vcs"`; `CLAUDE.md` "Facts the code doesn't show").

Declaring a version was not enough on its own. #81 listed "Bump `PROOF_VERSION` on a wire change" as UNENFORCED, and
studio generates its types from the schema (#71), so a shape change shipped under an old version would break it
silently. Later the two versions were confused the other way: a tape builder labelled runs with the installed
package, and an audit fix that read the manifest's `proof_version` instead "would have printed the wire version 1.16
as the release" (#164, audit pack `pack-argus-proof-969f336a17`).

## Decision drivers

- A consumer must refuse an incompatible major instead of misreading it (#1, #15).
- The committed schema must not drift from the models (#1, "`argus-proof schema --check` in CI").
- A rule with no check is not a rule: the bump rule needed one (#81, #88).
- The same versioning code was being re-implemented in every repo; it should be shared (#18).
- The wire version is not the release, and a run must record which release ran it (#164).

## Considered options

1. **A `PROOF_VERSION` of its own on every top-level model, a generated schema checked in CI, and a per-version shape
   digest in the tests.** Chosen (#15, #88).
2. **Read the release from the manifest's `proof_version`.** Rejected: that is the wire version, not the release
   (#164).
3. **Tie the wire to the package version.** Not recorded as considered.

## Decision

- `models.py` is the API contract (`CLAUDE.md` "Facts the code doesn't show"). `PROOF_VERSION` moves on its own: a
  minor bump for an additive change, a major for a breaking change to an existing field's shape or meaning. The
  version history is kept in the comment block above `PROOF_VERSION` in `src/argus_proof/models.py`.
- Every top-level model stamps `proof_version` through `_Versioned` and refuses a major outside
  `SUPPORTED_PROOF_MAJORS` with a `ProofError` (`check_proof_version`; #15). The machinery comes from
  `argus_cortex.wire` (`make_versioned_base`, `check_version`, `wire_schema`); proof keeps its own field name, version
  and error type (#18).
- `argus-proof schema` writes `schema/proof-wire.schema.json` itself through `argus_cortex.wire.sync_schema`, and CI's
  post-test runs `argus-proof schema --check` (#15, #147; `.github/workflows/ci.yml`). Don't redirect its stdout into
  the file: it prints a status line (#71).
- `tests/test_schema.py::SCHEMA_DIGESTS` records a digest of the schema's shape, descriptions stripped, for each
  version since 1.5. `test_a_wire_change_bumps_proof_version` fails when the shape changes under a recorded version.
  An existing entry is never edited (#88; comment above `SCHEMA_DIGESTS`).
- Since wire 1.17, `RunManifest.proof_release` and `SpeechRunManifest.proof_release` record `argus_proof.__version__`,
  the release that ran the run; manifests written earlier carry `None` (#164, #175).

## Consequences

- Good: a consumer accepting `1.x` keeps working across additive releases, and an unknown major fails loudly (#15).
- Good: studio can generate its types from the committed schema (#71).
- Good: a shape change without a bump fails a test, checked by adding a wire field during #88.
- Bad: a bump is recorded by hand in two places, the history comment in `models.py` and the digest table in
  `tests/test_schema.py` (comment above `SCHEMA_DIGESTS`).
- Bad: the digest strips descriptions so prose can change freely (`tests/test_schema.py`), which means a change of
  meaning with no change of shape needs a bump by judgement, as 1.6's new safety default did (`models.py` history).

## When to revisit

Not recorded.

## Sources

- #1 and #15 (`PROOF_VERSION`, the major check, the committed schema and its CI check).
- #18 (the versioning helpers move to the shared library).
- #71 (stream frames in the schema; the stdout redirect warning).
- #81 and #88 (the bump rule gets `test_a_wire_change_bumps_proof_version`).
- #147 (`schema` uses `argus_cortex.wire.sync_schema`).
- #164 and #175 (`proof_release`, wire 1.17; audit pack `pack-argus-proof-969f336a17`).
- `src/argus_proof/models.py`, the version history above `PROOF_VERSION`.
- `CLAUDE.md` "Must never happen" (the schema and `PROOF_VERSION` rows) and "Facts the code doesn't show".
- [cortex ADR-0002](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0002-share-code-through-cortex-and-talk-over-http.md).
