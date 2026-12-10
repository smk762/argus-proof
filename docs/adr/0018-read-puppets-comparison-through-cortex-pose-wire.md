---
status: proposed
date: 2026-12-10
deciders: [smk762]
supersedes: []  # narrows ADR-0014's "Client" bullet for /compare only; the rest of 0014 stands
superseded-by: []
tags: [pose, wire, boundaries]
---

# 0018. Read puppet's comparison through argus-cortex's `pose_wire`, not a local copy

## Context and problem

[ADR-0014](0014-take-pose-from-argus-puppet-and-never-let-it-fail-a-run.md) had `PuppetClient` mirror only the
puppet fields proof reads. For `POST /compare` that meant two copies of puppet's contract in proof: `PuppetComparison`
(no limits at all) and the published `PoseComparison`. They drifted. An audit finding said `close_excess` could be
negative, and proof widened it to `[-1, 1]` in wire 1.12, but puppet clamps it (`max(0, close_share - baseline)`) and
validates it as a `Unit`. So proof documented, and every reader of its reply inherited, a range the source of truth
rules out (#217).

## Decision drivers

- argus-cortex 0.20 ships `pose_wire`, puppet's wire contract, so that curator, proof, lens, darkroom and mint stop
  hand-parsing puppet's replies (argus-cortex CHANGELOG 0.20.0, argus-puppet#1).
- A finding whose guard lives in another repo reads as a defect here; only the contract says whether it can happen
  (#217).

## Considered options

1. **Validate `/compare` with `pose_wire.PoseSetComparison`, and test proof's republished limits against it.**
2. **Keep the local copy and keep 1.12's `[-1, 1]` as reader tolerance.** Rejected: it keeps a range the contract
   rules out, and nothing stops the next drift (#217).

## Decision

- `PuppetClient.compare` validates puppet's reply with `argus_cortex.pose_wire.PoseSetComparison`
  (`scoring/scorers/pose.py`). A reply outside the contract is a refused puppet answer: the comparison reads "not
  checked" and the run goes on (ADR-0014's degrading rule is unchanged).
- `PoseComparison.close_excess` is back in `[0, 1]` (wire 1.20).
- `test_scorers_pose::test_proofs_pose_comparison_keeps_cortexs_limits` fails when a field `PoseComparison` shares
  with `PoseSetComparison` has other limits than cortex's.
- `/health`, `/stats` and `/pose` still go through proof's mirrored fields (ADR-0014); moving them is the same change.

## Consequences

- Good: one contract for puppet's comparison across the suite; a drift fails CI here.
- Bad: proof is tied to argus-cortex >= 0.20, and a puppet reply that breaks one of the contract's cross-field rules
  (which puppet does not produce) loses the comparison instead of being read loosely.

## When to revisit

When puppet's wire gets a new major, or when `/stats` and `/health` move to `pose_wire` too.

## Sources

- smk762/argus-proof#217; argus-cortex CHANGELOG "0.20.0" (`pose_wire`); ADR-0014 "Decision".
