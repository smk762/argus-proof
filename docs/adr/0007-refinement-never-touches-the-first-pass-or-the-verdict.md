---
status: proposed
date: 2026-07-09
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [hitl, refinement, review]
---

# 0007. Refinement is a separate layer over the passing subset; it never touches the first pass or the verdict

## Context and problem

The quality stage (automated gate plus HITL review) decides pass or fail per image. Between several "good" configs, a
binary verdict can't tell which is better. #7 asked for an optional second pass: re-rank the passing subset 1-5 with
free-text notes, stored "as a refinement layer on the `EvalReport` (doesn't overwrite the first-pass ratings)". Its
acceptance: "both first-pass and refined scores are retained" (#7).

Without a rule, a re-rank could overwrite `hitl_rating` and lose the original decision, or could rank images that
never passed, which would mix the two stages.

## Decision drivers

- Keep both the original decision and the refined ordering (#7, "Acceptance").
- Refinement is a deliberate second pass over a known set, so a request that misses that set is an error, not a no-op
  (#31; `apply_refinement` docstring).
- A rank must never sit on an image that no longer passes (fbe7372, review fixes to #31).

## Considered options

1. **A separate `ImageScores.refinement` layer, writable only for passing images.** Chosen (#31).
2. **Silently ignore an update for a non-passing or unknown image.** Rejected: refining one raises `RefinementError`
   "rather than silently no-op'ing" (#31).

No other options are recorded.

## Decision

- `Refinement` (`rank` 1-5, `notes`, `rater`) lands in `ImageScores.refinement`. It never overwrites the first-pass
  `hitl_rating`, `reject_reasons` or `passed`, nor the run's `aggregate` or `verdict` (#31;
  `src/argus_proof/refinement.py` module docstring; `README.md` "HITL review & refinement").
- `refinement.passing_subset` is the images with `passed` true. `apply_refinement` returns a copy and raises
  `RefinementError` if any update targets an image outside that subset (#31). `POST /report/{run_id}/refine` answers
  400 for one (`tests/test_server.py::test_refine_non_passing_image_400`).
- A later HITL review that takes an image out of the passing set clears its refinement, so "refinement implies
  passing" holds at rest (`reports.apply_hitl`; fbe7372).
- `refined_ranking` lists the passing subset best-first: refined ranks first, then `hitl_rating`, then `image_id`
  (#31).
- Enforced by `tests/test_refinement.py::test_refinement_does_not_touch_first_pass_or_verdict` and
  `test_refining_non_passing_image_raises` (`CLAUDE.md` "Must never happen").

## Consequences

- Good: the verdict a run was gated on can't be changed by a re-rank, and the original ratings stay readable (#7, #31).
- Good: the layer was additive on the wire: wire 1.2 (`models.py` version history; fbe7372).
- Bad: regenerating variants for refinement is not part of this layer; #31 leaves it to another harness run through the
  generation backend.
- Bad: items deferred at merge were a per-report lock for concurrent refine and HITL, a retract path and passing
  semantics per group rather than per frame (fbe7372). A retract (`rank=None`) was added later for #35
  (`RefinementImageUpdate` docstring), and report writes now take a per-run `flock` (`CLAUDE.md` "Must never
  happen", the concurrent-write row). Group-versus-frame semantics: Not recorded since.

## When to revisit

Not recorded.

## Sources

- #7 (the refinement stage and its acceptance) and #31 (the implementation).
- Commit fbe7372 (review fixes: wire 1.2, HITL downgrade clears refinement, deferred items).
- #35 (retracting a refinement), per the `RefinementImageUpdate` docstring.
- `src/argus_proof/refinement.py`, `src/argus_proof/reports.py` (`apply_hitl`).
- `tests/test_refinement.py`, `tests/test_server.py`.
- `README.md` "HITL review & refinement"; `CLAUDE.md` "Must never happen", the refinement row.
