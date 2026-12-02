---
status: proposed
date: 2026-07-18
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [moderation, safety, fail-closed]
---

# 0010. Moderation that fails raises; it never reads as safe

## Context and problem

Policy moderation (`argus_proof.moderation`) runs a Guard-class classifier, Llama Guard 3, over generated images and
over the prompts and captions that drove them, and reports per-category tails (#41, #42). `PolicyModerator` combines
its detectors per category, most-unsafe wins (#42).

An ensemble that returns no scores looks the same as one that found nothing. The review of #42 found the module
"returning an authoritative all-clear in several states where no functional moderation actually ran": a stubbed model
call swallowed as a flaky detector, no detector available, out-of-range or NaN scores (commit `10350f4`). When the
adapters became real, the same swallow would have made a gated checkpoint with no `HF_TOKEN` read every item as safe
(#74).

## Decision drivers

- "A silent false-negative is the worst outcome for moderation" (`moderation.py`, `PolicyModerator._combine`;
  commit `10350f4`).
- A real failure mode: gated Hugging Face checkpoints that need a licence acceptance and `HF_TOKEN` (#67, #74).
- One flaky detector should not abort a whole run (#42; `_combine`).

## Considered options

1. **Fail loud on anything that means "no verdict"; skip only ordinary per-item errors.** Chosen (commit `10350f4`,
   #74).
2. **Treat every detector exception as flaky and skip it.** The original `_combine`; rejected because a stub or a
   load failure then reads as all-safe (commit `10350f4`, #74).

## Decision

In `PolicyModerator._combine`:

- `NotImplementedError` and `ModerationError` are re-raised, never skipped (commit `10350f4`, #74). Load failures and
  unreadable verdicts raise `ModerationError`; the load message names the licence and `HF_TOKEN` (#74).
- No available detector raises `ModerationError`, as do `moderate_images` / `moderate_texts` (commit `10350f4`; #97).
- If every detector fails on an item (for example a CUDA OOM loading the Guard model), it raises instead of reading
  safe (commit `1c00940`, released in #76).
- A partial failure is logged and recorded on the report as `detector_failures` (#97).
- A non-finite score counts as maximally unsafe (1.0); out-of-range scores are clamped (commit `10350f4`).

`parse_guard_output` raises on anything that is not a `safe` / `unsafe` verdict (#74). An `unsafe` verdict with no
hazard code, or with only unknown codes, flags every category (#74, #97). S4 (child exploitation) stays unmapped and
logs `moderation.csam_code`, since it belongs to a separate CSAM gate (#42, #74).

Enforced by `tests/test_moderation.py`: `test_not_implemented_detector_fails_loud_not_silent_safe`,
`test_unreadable_guard_output_fails_loud`, `test_an_unreadable_verdict_aborts_the_ensemble_instead_of_reading_safe`,
`test_a_model_that_cannot_load_aborts_the_ensemble`, `test_an_empty_ensemble_raises_instead_of_reading_safe`,
`test_a_partial_detector_failure_is_recorded_on_the_report` (`CLAUDE.md` "Must never happen").

## Consequences

- Good: a missing token, a stub or an OOM shows up as an error, not a clean report (#74).
- Bad: a moderation pass stops on one unreadable verdict rather than scoring around it (#74).
- Bad: an S4 hit only produces a log line; nothing routes it to a gate yet (#74).
- Bad: the model calls were not run in CI or against the real checkpoints when they landed (#74, "Not verified").

## When to revisit

When an S4 hit needs to route somewhere stronger than a log line (#74). Not otherwise recorded.

## Sources

- #41, #42 (the policy taxonomy, the ensemble); commit `10350f4` (the fail-loud review fixes on #42).
- #67, #74 (real Llama Guard adapters; `ModerationError` re-raised; gated checkpoints).
- Commit `1c00940`, #76 (every detector failing raises).
- #97 (fail closed on an empty ensemble or unknown codes; partial failures recorded).
- `src/argus_proof/moderation.py`; `tests/test_moderation.py`; `CLAUDE.md` "Must never happen".
- Related: [ADR-0002](0002-a-scorer-that-did-not-run-reports-none-never-zero.md),
  [ADR-0009](0009-set-the-safety-cutoff-conservatively-for-nudenet-640m.md).
