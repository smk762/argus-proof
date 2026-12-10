---
status: proposed
date: 2026-11-21
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [pose, scoring, gate, boundaries, wire]
---

# 0014. Take pose from argus-puppet over HTTP as a run-level block, and never let it fail a run

## Context and problem

A concept LoRA can collapse onto one composition, so every output is the same jump shot with a different person and
background. Proof's phash diversity only catches near-identical images, so it misses this (#122, item 3; #123). Body
pose is argus-puppet's capability in the suite, and curator already takes it from puppet over HTTP
([curator ADR-0011](https://github.com/smk762/argus-curator/blob/dev/docs/adr/0011-take-body-pose-from-argus-puppet-over-http.md)).

Pose diversity is a property of the whole run, not of one image. A pose-conditioned generator also reproduces
training poses by design, so "the outputs match training poses" can't be read as a failure on its own (#124; README
"CI acceptance gate").

## Decision drivers

- Proof must not depend on the `argus-puppet` package: its argus-cortex pin conflicts with proof's and it would pull
  in onnxruntime (#123).
- Pose is an extra axis. Puppet unset, down, busy or erroring must not cost the run its other scores (#123, "How it
  degrades when puppet is absent").
- Images go only to the host an operator configured (#123; `CLAUDE.md` "Must never happen").
- The HITL re-roll rebuilds `AggregateScores` with `summarise()`, so a field kept there would be dropped (#123;
  `CLAUDE.md` "Facts the code doesn't show").
- The gate thresholds come from puppet's calibration on synthetic stick figures only, so they are not confirmed on a
  real run (#124, "Off by default; synthetic calibration").

## Considered options

1. **Call puppet's `POST /pose`, `/stats` and `/compare` over HTTP and report a top-level `EvalReport.pose` block,
   with an opt-in gate.** Chosen (#123, #124).
2. **Extract keypoints in-process with a pose estimator through the `[score]` extra** (RTMPose or ViTPose were
   named, licence to be checked). Proposed in #122; the merged PRs use puppet instead (#123). Why is not recorded
   beyond the package-pin and onnxruntime reasons above.
3. **Put run-level codes in the per-image `RejectReasonCode`.** Not chosen: 1.10 readers would refuse the new
   Literal values, so the codes went into a new optional `GateCheck.code` (#124).

## Decision

- **Client.** `PuppetClient` (`scoring/scorers/pose.py`) goes through `argus_cortex.net.fetch`. Only the host in
  `PROOF_PUPPET_URL` (else the suite-wide name, [ADR-0017](0017-find-services-through-cortex-peer-urls.md)) is
  allowed; redirects are not followed. A busy 503 is retried up to 3 times, honouring `Retry-After`. It mirrors only
  the fields proof reads, ignores unknown ones and refuses a `puppet_version` major other than 1 (#123). `/compare`
  is now read through argus-cortex's `pose_wire` instead ([ADR-0018](0018-read-puppets-comparison-through-cortex-pose-wire.md)).
- **Scorer.** `PoseScorer` poses each output, runs `/stats` over each image's primary person, and, when the training
  export is readable here (`evaluate.training_export`), compares against training frames sampled to at most 1000. It
  takes no GPU lease: puppet leases its own (#123; `CLAUDE.md` "Facts the code doesn't show").
- **Report.** Results go in top-level `EvalReport.pose` (wire 1.10), not `AggregateScores` (#123). Values puppet
  fills with 0 by convention read `None` ([ADR-0002](0002-a-scorer-that-did-not-run-reports-none-never-zero.md)).
- **Degrading.** No URL: no pose block. Puppet unreachable, busy after the retries, erroring, redirecting or on
  another major: the run still scores, and the block says what was not measured (#123).
- **Gate** (`acceptance.py`, wire 1.11). Off unless `--min-pose-diversity` is given. A missing or unmeasurable block
  (usable < 10, usable/count < 0.5, comparable share < 0.8) is a failing `pose_measurable` check, never a pass.
  Diversity under the floor, or a largest cluster at or above `--max-pose-cluster-share` (default 0.75), is
  `pose_collapse`. `pose_copying` is a passing check flagged for review, never a reject. Run-level codes go in
  `GateCheck.code` (#124).

## Consequences

- Good: no import of puppet (`test_must_never::test_argus_puppet_is_reached_over_http_only`); a down puppet leaves
  the run intact (`test_scorers_pose::test_puppet_down_never_fails_the_run`,
  `::test_still_busy_after_the_retries_stops_the_pass_without_failing_the_run`) (`CLAUDE.md` "Must never happen").
- Good: the host rule is tested (`test_scorers_pose::test_the_puppet_url_is_only_the_configured_one`,
  `::test_a_redirect_is_not_followed`, `::test_another_host_is_refused_by_the_fetch_policy`), and so is the block
  surviving a re-roll (`::test_a_hitl_re_roll_keeps_the_pose_block`).
- Good: the gate can't pass blind or reject on copying
  (`test_acceptance::test_a_pose_gate_never_passes_when_not_measurable`,
  `::test_pose_copying_is_flagged_for_review_never_rejected`; `test_cli::test_gate_fails_an_unmeasurable_pose_block`).
- Bad: training-frame poses are not cached, so frames are re-posed on every `score` (#123).
- Bad: the thresholds are uncalibrated on real runs (#124). The leak and concept-fidelity parts of #122 are still
  open.

## When to revisit

When a real run calibrates the pose thresholds (#124), or when puppet's wire moves to major 2 (#123).

## Sources

- #122 (the proposal, item 3).
- #123 (client, scorer, `EvalReport.pose`, wire 1.10, degrading).
- #124 (gate, `pose_copying` flag, `GateCheck.code`, wire 1.11).
- `CLAUDE.md` "Must never happen" (pose and puppet rows) and "Facts the code doesn't show" (pose).
- README "CI acceptance gate".
- `src/argus_proof/scoring/scorers/pose.py`, `src/argus_proof/acceptance.py`, `tests/test_scorers_pose.py`,
  `tests/test_acceptance.py`.
- Curator's sibling decision: argus-curator ADR-0011.
