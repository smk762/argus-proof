---
status: proposed
date: 2026-10-26
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [licensing, safety, boundaries]
---

# 0008. Reach NudeNet over HTTP; never import AGPL code in-process

## Context and problem

Proof's safety scorer first ran NudeNet in-process: #25 added a `NudeNetDetector` that imported `nudenet` lazily
behind the `[score]` extra. NudeNet is AGPL-3.0, "which conflicts with this MIT package" (#53, "Why"). argus-curator
already avoided that by calling a NudeNet server over HTTP (#53; smk762/argus-curator#24).

The in-process detector also scored differently from curator: proof counted every `*_EXPOSED` class as unsafe, so bare
feet, belly or armpits lowered `safety`, while curator counted five classes (#53, "Why").

## Decision drivers

- Licence: proof is MIT, and importing an AGPL package puts it under the AGPL (#53; comment on `AGPL` in
  `tests/test_must_never.py`).
- One detector and one exposed-class set across the suite, so the same image scores the same in curator and proof
  (#53). The suite later consolidated on one shared 640m server (#80, smk762/argus-cortex#79).
- The ban was prose only: #81 listed "Never import `nudenet` in-process" as UNENFORCED, and #88 added the check.
- Suite-wide, [cortex ADR-0002](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0002-share-code-through-cortex-and-talk-over-http.md)
  already sends AGPL capabilities to their own HTTP service.

## Considered options

1. **Post each image to a NudeNet server through argus-cortex's `NudeNetClient`.** Chosen (#53).
2. **Import `nudenet` in-process behind an optional extra.** Shipped in #25, then removed in #53 for the AGPL
   conflict.

## Decision

- Proof never imports `nudenet` or `ultralytics`. `tests/test_must_never.py::test_no_agpl_package_is_imported_in_process`
  parses every module's AST for `import`, `from`, `importlib.import_module` and `__import__` of either (#88;
  `CLAUDE.md` "Must never happen"). argus-ci's `agpl-import` suite rule will catch the same once its `v1` tag carries
  it (#88; `CLAUDE.md`). Why `ultralytics` is on the list beyond being AGPL-3.0: Not recorded.
- `scoring/scorers/safety.py::NudeNetDetector` posts images through `argus_cortex.moderation.NudeNetClient`. Without a
  URL it reports `is_available() == False` and the orchestrator skips it (#53). The URL is `PROOF_NUDENET_URL`, else
  the suite-wide `ARGUS_NUDENET_URL` ([ADR-0017](0017-find-services-through-cortex-peer-urls.md); `README.md`
  "Scoring").
- "Unsafe" is cortex's `DEFAULT_EXPOSED_LABELS`: exposed buttocks, breasts, genitalia and anus, the set curator uses
  (#53).
- `NudeNetDetector.detector()` asks the server which model it runs, and the safety scorer's provenance records
  `nudenet-640m`, `nudenet-320n` or `nudenet`. Cross-run stats slice by `safety_detector`, so 320n and 640m figures are
  never pooled (#80, #85). The cutoff for 640m is [ADR-0009](0009-set-the-safety-cutoff-conservatively-for-nudenet-640m.md).
- NudeNet's weights are not shipped in proof's image; they live in argus-retina's image
  (`tests/test_must_never.py::test_the_image_fetches_no_model_weights` and its comment).

## Consequences

- Good: proof stays MIT, and curator and proof agree on what counts as unsafe (#53).
- Good: the ban is a test, checked by adding `import nudenet` during #88.
- Bad: safety scoring needs a running NudeNet server. With none configured, the safety axis is skipped, not scored
  (#53; [ADR-0002](0002-a-scorer-that-did-not-run-reports-none-never-zero.md)). What a failed check reads as is
  [ADR-0010](0010-moderation-that-fails-reads-as-unsafe.md).
- Bad: the HTTP detector was first tested against a fake server only; #53 reused the client curator had tested live.
  The detector check in #85 was run live.
- Bad: after the switch, images whose only exposed detections are feet, belly, armpits or a male chest score `safety`
  1.0 instead of being penalised (#53, "Behaviour change").

## When to revisit

Not recorded.

## Sources

- #25 (the first, in-process NudeNet ensemble).
- #53 (NudeNet over HTTP through cortex; the five-class exposed set); smk762/argus-cortex#15 (the client it needed).
- #80 and #85 (record the detector; the shared 640m server, smk762/argus-cortex#79).
- #81 and #88 (`test_no_agpl_package_is_imported_in_process`); smk762/argus-ci#16 (the suite-rules catalogue).
- smk762/argus-curator#24 (curator's HTTP NudeNet client).
- `src/argus_proof/scoring/scorers/safety.py`; `tests/test_must_never.py`.
- `CLAUDE.md` "Must never happen", the AGPL row; `README.md` "Scoring".
- [cortex ADR-0002](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0002-share-code-through-cortex-and-talk-over-http.md).
