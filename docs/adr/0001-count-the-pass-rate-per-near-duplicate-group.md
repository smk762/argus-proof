---
status: proposed
date: 2026-07-08
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [scoring, statistics, acceptance]
---

# 0001. Count the pass rate per near-duplicate group, not per image

## Context and problem

Proof generates a sample grid from a LoRA and reports how much of it passes. A Monte-Carlo grid can return several
near-identical images, and counting each one inflates the pass rate (#6, "What"). A LoRA that renders one good image
four times would look four times as good as it is.

A bare rate also hides how much evidence backs it: 3/4 and 300/400 are both 0.75 (#24).

## Decision drivers

- Issue #6's acceptance: "pass-rate math counts collapsed groups, not raw frames".
- The rule is one an agent could break without noticing, so it sits in the CLAUDE.md "Must never happen" table with a
  test behind it (#88; `CLAUDE.md` "Must never happen").
- Acceptance has to stay meaningful at small N: "a lucky 3/3 won't clear a 0.75 CI floor" (#24).

## Considered options

1. **Collapse near-duplicates into groups and divide passed groups by groups.** Chosen (#19, #20).
2. Other options: Not recorded.

## Decision

`pass_rate = n_passed / n_groups` (#19). A `Deduper` assigns each image a `duplicate_group`; `PhashDeduper` joins
images whose 64-bit pHash is within 5 bits into connected components, labelled in first-appearance order (#20).
`scoring/summary.group_outcomes` collapses the rows: a group passes if any member passed, needs review if any member is
undecided, and fails otherwise. An image with no `duplicate_group` is its own group, so `n_groups == n_images` when no
deduper ran (`scoring/summary.group_labels`; `CLAUDE.md` "Must never happen"). The run verdict compares this rate with
`GateConfig.run_pass_rate` (`scoring/summary.build_verdict`).

The acceptance gate's `min_pass_rate_ci_lower` takes the Wilson lower bound of `n_passed` over `n_groups`
(`acceptance.evaluate_acceptance`, `stats.wilson_lower_bound`; #24). A report with more passes than groups is
counting on another basis; it fails that check instead of being clamped, because clamping would inflate the bound
(#97).

Phash dedup and diversity always run, even when a run picks a subset of scorers, because the pass rate counts their
groups (#128).

## Consequences

- Good: near-duplicate clusters can't inflate the rate (`tests/test_scoring.py::test_pass_rate_counts_groups_not_frames`:
  four near-duplicate passes plus one distinct fail give 1/2, not 4/5).
- Good: the Wilson bound keeps small runs honest without scipy (#24; `README.md` "CI acceptance gate").
- Bad: one passing member passes the whole group (`test_group_passes_if_any_member_passes`), so the rate says nothing
  about how many frames in a cluster failed.
- Bad: pHash only catches near-identical images. A LoRA that collapses onto one composition with different people
  is not grouped; run-level pose diversity covers that ([ADR-0014](0014-take-pose-from-argus-puppet-and-never-let-it-fail-a-run.md); #123).

## When to revisit

Not recorded.

## Sources

- smk762/argus-proof#6 (diversity and near-duplicate collapse; acceptance criterion).
- smk762/argus-proof#19 (scorer spine: `pass_rate = passed_groups / n_groups`).
- smk762/argus-proof#20 (`PhashDeduper`, threshold 5).
- smk762/argus-proof#24 (Wilson interval, `min_pass_rate_ci_lower`).
- smk762/argus-proof#88 (the must-never table).
- smk762/argus-proof#97 (inconsistent pass count fails instead of clamping).
- smk762/argus-proof#123 (pose diversity beyond pHash).
- smk762/argus-proof#128 (dedup and diversity always run).
- `CLAUDE.md` "Must never happen" (pass-rate row); `README.md` "Scoring", "CI acceptance gate".
- `src/argus_proof/scoring/summary.py`, `src/argus_proof/acceptance.py`, `src/argus_proof/stats.py`.
