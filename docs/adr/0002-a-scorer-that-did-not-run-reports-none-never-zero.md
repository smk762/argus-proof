---
status: proposed
date: 2026-07-08
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [scoring, wire, acceptance]
---

# 0002. A scorer that did not run reports None, never 0.0

## Context and problem

Every metric in an `EvalReport` is optional: a scorer may not be installed, may not apply to the run, or may lack the
inputs it needs (#15). If an axis that wasn't measured reads `0.0`, it looks like a measured failure. It drags down the
weighted composite, fails a hard gate, and lowers the run mean.

Issue #106 showed the cost. ArcFace returned `0.0` when it found no face, so a helmeted or non-human subject got an
identity mean of 0.0: `--min-identity` failed, an `identity` hard gate auto-failed every image, and the composite
dropped, though identity had never been measurable (#106).

## Decision drivers

- "Not measured" has to stay distinct from "measured, low" (#106, option 1).
- A face LoRA that loses its face should still be penalised (#106; #128).
- Acceptance can't pass on evidence that doesn't exist: "a metric that wasn't measured fails its check" (#24).

## Considered options

For the no-face case (#106, decided in #128):

1. **Return `None` only when no reference has a face either.** Taken (#128).
2. **Let the caller set the target category, so ArcFace doesn't run for non-face subjects.** Taken (#128).
3. **Return `None` whenever an output has no face.** Rejected: a face LoRA that lost its face would no longer be
   penalised (#106; #128).

Other options for the general rule: Not recorded.

## Decision

A scorer returns `None` for an image it can't measure, and the orchestrator leaves that metric unset
(`scoring/orchestrator._score_images`; the `ImageScorer` contract, #19). A scorer whose dependencies are missing
reports `is_available() == False` and is skipped (#20; `CLAUDE.md` "Facts the code doesn't show").

- The composite is renormalised over the metrics present, so a missing scorer isn't a phantom zero
  (`scoring/gate.py`; #19).
- Identity and likeness read `None` without references (#21, #104). Identity reads `None` for a non-`identity`
  target category and when no reference has a face; an `identity` run whose output has no face still scores `0.0`
  (#128).
- Safety reads `None` when no detector can score the image (`test_scorers_safety::test_no_detector_can_score_returns_none`).
- Pose values that argus-puppet fills with 0 by convention (diversity under two usable poses, close share with none
  eligible, coverage divergence with an empty side) read `None` (#123; [ADR-0014](0014-take-pose-from-argus-puppet-and-never-let-it-fail-a-run.md)).
- Downstream, an unmeasured metric fails its acceptance check (#24), and `score --require-scorers` exits 2 when the
  inputs leave a required metric empty (no references, or a non-`identity` category for `identity`) (#153).

## Consequences

- Good: a report says which axes were measured. The CLAUDE.md row lists the tests that hold this for identity,
  likeness, safety, pose and the skip path (`CLAUDE.md` "Must never happen").
- Bad: the row is marked "Partial" in CLAUDE.md: no single check covers every scorer, so a new scorer needs its own
  test (`CLAUDE.md` "Must never happen").
- Bad: an `identity` run whose output loses its face still reads `0.0` by design (#128).

## When to revisit

Not recorded.

## Sources

- smk762/argus-proof#15 (metrics optional, so an unrun scorer stays `None`).
- smk762/argus-proof#19 (scorer protocol returns `None` when it doesn't apply; renormalised composite).
- smk762/argus-proof#20 (`is_available()` skip).
- smk762/argus-proof#21, #104 (identity and likeness `None` without references).
- smk762/argus-proof#24 (an unmeasured metric fails its gate check).
- smk762/argus-proof#106, #128 (ArcFace `0.0` on non-face subjects; options and outcome).
- smk762/argus-proof#123 (puppet's 0-by-convention values read `None`).
- smk762/argus-proof#153 (`--require-scorers` refuses an unmeasurable metric).
- `CLAUDE.md` "Must never happen" (the made-up `0.0` row and its tests), "Facts the code doesn't show".
- `src/argus_proof/scoring/orchestrator.py`, `src/argus_proof/scoring/gate.py`.
