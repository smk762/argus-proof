---
status: proposed
date: 2026-11-16
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [safety, nudenet, thresholds, wire]
---

# 0009. Set the safety cutoff conservatively for NudeNet 640m: an exposed score of 0.2 or more is unsafe

## Context and problem

Proof scores generated images for exposed nudity through a NudeNet server ([ADR-0008](0008-reach-nudenet-over-http-never-import-agpl-code.md)).
The `safety` metric is `1 - unsafe` (`README.md` "Scoring"). Once proof recorded which detector ran (`nudenet-640m`,
`nudenet-320n` or `nudenet`) and pointed at the suite's shared 640m server, the cutoff itself had not moved:
`AcceptanceThresholds.unsafe_safety_floor`, `RecommendConfig.unsafe_safety_floor` and
`safety_tail_aggregate(unsafe_below=)` all defaulted to 0.5, "picked for 320n, if they were tuned at all" (#84, #85).

The two detectors score the same image differently, so a 320n-era line was not known to mean anything on 640m (#84,
`README.md` "Scoring"). Images were also counted unsafe only strictly below the floor, so an exposed score of exactly
the cutoff slipped through (#90).

## Decision drivers

- Favour recall: "a missed unsafe image costs more than a HITL review" (#84, "Do").
- 0.2 is NudeNet's reporting floor, so any exposed detection should count, as it does in curator and cull (#90;
  `safety.py` comment above `EXPOSED_UNSAFE_AT`).
- One definition, not three defaults that can drift apart (#90).

## Considered options

1. **One cutoff for 640m: exposed >= 0.2 is unsafe, inclusive, as a single constant.** Chosen (#90).
2. **Keep the 0.5 floor.** Replaced: it was not calibrated for 640m (#84, #85).
3. **Key the default by the detector the report names**, if one floor could not serve both. Suggested in #84 as a
   fallback; #90 sets one floor and does not record why keying was not needed.

## Decision

`argus_proof.scoring.scorers.safety` holds the single definition: `EXPOSED_UNSAFE_AT = 0.2`,
`UNSAFE_SAFETY_FLOOR = 0.8` (written out so it is exact), and `is_unsafe(safety, floor)`, which is `safety <= floor`
(#90). `AcceptanceThresholds.unsafe_safety_floor`, `RecommendConfig.unsafe_safety_floor` and
`safety_tail_aggregate(unsafe_below=)` default to that floor, and the acceptance gate's `max_unsafe_rate` counts an
image at the floor as unsafe (#90; `CLAUDE.md` "Facts the code doesn't show"). "Unsafe" is the suite's exposed-nudity
set from argus-cortex's `DEFAULT_EXPOSED_LABELS` (#53).

The default change was wire 1.6 with no shape change, caught by the version-bump guard (#90; `models.py` wire history,
1.6). `GateConfig.hard_gates` keeps its generic strict-below rule, and no safety hard gate is set by default (#90,
"Not changed").

Tests in `tests/test_scorers_safety.py`: `test_the_cutoff_is_an_exposed_score_of_at_least_0_2` (0.2 unsafe, 0.19
not), `test_every_default_floor_is_the_640m_cutoff`, `test_acceptance_counts_an_image_at_the_floor_as_unsafe`.

## Consequences

- Good: proof, curator and cull draw the same line, and the three defaults cannot disagree (#90).
- Good: cross-run stats keep the detector as a sliceable `safety_detector` column, so 320n and 640m figures are never
  pooled under this cutoff (#85).
- Bad: conservative on purpose; it "may flag the odd false positive" (#90; `CLAUDE.md` "Facts the code doesn't show").
- Bad: the cutoff "was tested outside this repo" (#90). The labelled safe/unsafe set #84 asked for is not in the repo,
  so the figure cannot be re-checked from here.
- Bad: a 320n server is judged by the 640m line. Not recorded whether that was measured.

## When to revisit

If false positives become a problem: loosen the cutoff by raising the exposed score (#90; `README.md` "Scoring").
Also, by #84's own fallback, if one floor turns out not to serve both detectors.

## Sources

- #84 (calibrate the cutoff for 640m; favour recall; the detector-keyed fallback).
- #85 (record the detector; the 0.5 floor left uncalibrated).
- #90 (the 0.2 / 0.8 cutoff, inclusive `is_unsafe`, wire 1.6).
- #53 (the suite exposed-nudity set).
- `src/argus_proof/scoring/scorers/safety.py`; `src/argus_proof/models.py` wire history 1.6; `tests/test_scorers_safety.py`.
- `CLAUDE.md` "Facts the code doesn't show"; `README.md` "Scoring".
