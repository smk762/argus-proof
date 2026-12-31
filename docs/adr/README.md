# Architecture decision records

argus-proof's own decisions, one per file, in the MADR format that
[cortex ADR-0001](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0001-record-architecture-decisions.md) sets
out. Suite-wide decisions live in [argus-cortex's `docs/adr/`](https://github.com/smk762/argus-cortex/tree/dev/docs/adr);
proof's records build on these:

- [cortex ADR-0002](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0002-share-code-through-cortex-and-talk-over-http.md):
  share code through argus-cortex; talk across repos over HTTP.
- [cortex ADR-0003](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0003-paved-roads-for-dangerous-operations.md):
  one cortex helper per dangerous operation (`fs`, `net`, `auth`, `limits`).
- [cortex ADR-0004](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0004-share-the-gpu-through-one-lease-contract.md):
  share the GPU through one lease contract.
- [cortex ADR-0005](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0005-dev-is-the-default-branch-main-only-takes-releases.md):
  `dev` is the default branch; `main` only takes releases.
- [cortex ADR-0009](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0009-containers-read-a-root-owned-group-readable-suite-file.md):
  containers read the suite file from a root-owned, group-readable directory mount.

Start a new record from [`0000-template.md`](0000-template.md) with the next free number, and add it to this table. An
accepted ADR is never edited: a change of mind is a new ADR that supersedes it, and only the old one's `status` and
`superseded-by` change.

The records below were backfilled from `CLAUDE.md` and merged PRs (#169). Agents drafted them; each stays `proposed`
until a person accepts it.

| ADR | Title | Status | Date |
|---|---|---|---|
| [0001](0001-count-the-pass-rate-per-near-duplicate-group.md) | Count the pass rate per near-duplicate group, not per image | proposed | 2026-07-08 |
| [0002](0002-a-scorer-that-did-not-run-reports-none-never-zero.md) | A scorer that did not run reports None, never 0.0 | proposed | 2026-07-08 |
| [0003](0003-hold-identity-references-out-of-the-training-set.md) | Hold identity references out of the training set, and refuse ones that aren't | proposed | 2026-07-08 |
| [0004](0004-pin-every-model-file-by-sha256.md) | Pin every model file by SHA256, never by name alone | proposed | 2026-07-08 |
| [0005](0005-version-the-wire-apart-from-the-package.md) | Version the wire apart from the package, and hold the version to a recorded shape | proposed | 2026-07-08 |
| [0006](0006-archive-rejects-as-metadata-keyed-by-run-and-seed.md) | Archive rejects as metadata keyed by `(run_id, seed)`; never keep their images | proposed | 2026-07-08 |
| [0007](0007-refinement-never-touches-the-first-pass-or-the-verdict.md) | Refinement is a separate layer over the passing subset; it never touches the first pass or the verdict | proposed | 2026-07-09 |
| [0008](0008-reach-nudenet-over-http-never-import-agpl-code.md) | Reach NudeNet over HTTP; never import AGPL code in-process | proposed | 2026-10-26 |
| [0009](0009-set-the-safety-cutoff-conservatively-for-nudenet-640m.md) | Set the safety cutoff conservatively for NudeNet 640m: an exposed score of 0.2 or more is unsafe | proposed | 2026-11-16 |
| [0010](0010-moderation-that-fails-reads-as-unsafe.md) | Moderation that fails raises; it never reads as safe | proposed | 2026-07-18 |
| [0011](0011-swap-generation-backends-by-config-behind-genbackend.md) | Swap generation backends by config behind `GenBackend` | proposed | 2026-07-08 |
| [0012](0012-the-server-never-resolves-a-client-path-and-has-a-read-only-mode.md) | The server never resolves a client path, and a read-only mode refuses every write | proposed | 2026-07-08 |
| [0013](0013-lease-the-gpu-per-run-and-per-scoring-pass-keep-nothing-resident.md) | Lease the GPU per run and per scoring pass; keep nothing resident | proposed | 2026-11-16 |
| [0014](0014-take-pose-from-argus-puppet-and-never-let-it-fail-a-run.md) | Take pose from argus-puppet over HTTP as a run-level block, and never let it fail a run | proposed | 2026-11-21 |
| [0015](0015-speak-through-argus-echo-with-per-run-clones-and-pinned-weights.md) | Speak through argus-echo over HTTP, with per-run clones, pinned weights and speaker-disjoint references | proposed | 2026-11-22 |
| [0016](0016-import-heavy-optional-dependencies-lazily.md) | Import heavy optional dependencies lazily, behind extras and `is_available()` | proposed | 2026-07-08 |
| [0017](0017-find-services-through-cortex-peer-urls.md) | Find services through cortex's `peer_url`: proof's variable first, a malformed URL is an error | proposed | 2026-11-23 |
| [0018](0018-read-puppets-comparison-through-cortex-pose-wire.md) | Read puppet's comparison through argus-cortex's `pose_wire`, not a local copy | proposed | 2026-12-10 |
| [0019](0019-require-a-service-token-for-write-routes-off-loopback.md) | Require a service token for write routes off loopback | proposed | 2026-12-16 |
| [0020](0020-score-training-face-leak-by-the-worst-output-against-the-training-set.md) | Score training-face leak against the training set's faces, by the worst output | proposed | 2026-12-17 |
| [0021](0021-refuse-an-unlisted-host-on-every-request.md) | Refuse an unlisted Host on every request, and trust proof's own service names | proposed | 2026-12-31 |

`0000-template.md` is cortex's template, not a decision; its link to ADR-0001 points at cortex's record.
