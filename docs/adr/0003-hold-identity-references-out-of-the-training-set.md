---
status: proposed
date: 2026-07-08
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [scoring, identity, data-leakage]
---

# 0003. Hold identity references out of the training set, and refuse ones that aren't

## Context and problem

Identity and likeness compare each output with a set of reference images. If a reference is one of the images the
LoRA trained on, the score measures memorisation, not likeness (#21). A leak makes every identity score meaningless
(#81).

At first this was a documented contract only: the scorer read `ScoreContext.reference_images` and trusted the caller
(#21). Issue #81 found the rule unenforced and named it the gap to close first.

## Decision drivers

- A leak is silent: the scores look good, not broken (#81).
- An exact-byte check misses the same photo re-encoded, resized or cropped, for example curator's crop of a source
  that is also in `references/` (#87).
- When a tier can't run, the report must say so rather than pass silently (#87, "Do").

## Considered options

1. **SHA256 of each reference against the export's training images.** Chosen (#88).
2. **Add a whole-image pHash tier within a tight Hamming distance.** Chosen (#91).
3. **Windowed hashing to catch crops (3 scales by 3x3 positions).** Rejected: true crop matches spread across 2 to
   22 bits and overlapped false positives (#91).
4. **Feature matching (for example ORB through OpenCV) to catch crops.** Not taken: a heavier dependency not added
   unasked (#91).

## Decision

`evaluate.check_held_out` compares the references with the export's training images: its files outside
`references/`, plus each `manifest.jsonl` row's `exported_path` and `abs_path` source (#87; `README.md` "Scoring").

- An exact copy is refused by SHA256, under any name (#88).
- With the `[score]` extra, a reference whose 64-bit pHash is within 6 bits (`NEAR_DUP_BITS`) of a training image is
  refused as a resized or re-encoded copy (#91). On real photos a resize plus JPEG q60 landed at 0 to 2 bits; trims of
  5% moved it 8 or more (#91).
- The refusal names each pair and how it matched (#91). The report's `scorers` gains a `held-out-references` row with
  `sha256+phash<=6`, `sha256`, or `not checked: …` (#91).

Identity and likeness read the one reference set, so the one check covers both (#104). It runs before generation on
`POST /run/stream` (400 before any GPU spend), before scoring in `score_images` (#88), and on `POST /score` before
anything is embedded (#108). Speech has its own held-out rule
([ADR-0015](0015-speak-through-argus-echo-with-per-run-clones-and-pinned-weights.md)).

## Consequences

- Good: the tests in the CLAUDE.md row cover exact copies at each entry point and resized or re-encoded copies
  (`test_evaluate::test_a_resized_or_reencoded_training_image_is_refused`; `CLAUDE.md` "Must never happen").
- Good: the curator case is covered: a reference that is the source of a training crop is caught, since `abs_path`
  sources are in the training set (#91).
- Bad: a crop of a training image is not caught. CLAUDE.md marks it **UNENFORCED** (#91; `CLAUDE.md` "Must never
  happen").
- Bad: without the `[score]` extra only the SHA256 tier runs, with a logged warning (#91).
- Bad: the check needs the training export readable on this host; otherwise the report row says it was not checked
  (#91).

## When to revisit

When crops of training images need catching: feature matching is the recorded next step (#91).

## Sources

- smk762/argus-proof#21 (the held-out contract on `ScoreContext`).
- smk762/argus-proof#81, #88 (the unenforced rule; `check_held_out` by SHA256 on `/run/stream` and `score_images`).
- smk762/argus-proof#87, #91 (the pHash tier, its calibration, the crop case and the rejected approaches).
- smk762/argus-proof#104 (likeness shares the reference set and the check).
- smk762/argus-proof#108 (`POST /score` runs the check before embedding).
- `CLAUDE.md` "Must never happen" (identity references row); `README.md` "Scoring".
- `src/argus_proof/evaluate.py` (`check_held_out`, `NEAR_DUP_BITS`, `HELD_OUT_CHECK`).
