---
status: proposed
date: 2026-12-17
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [scoring, identity, memorisation]
---

# 0020. Score training-face leak against the training set's faces, by the worst output

## Context and problem

A `concept` LoRA trained on many different real people (athletes in action from public-domain photos) can memorise
one of them and reproduce that person instead of the type. For a real person that is a quality failure and a
likeness-rights risk. Proof's face metric can't see it: ArcFace `identity` wants a *high* match to *held-out*
references of one person, reads `None` unless the run is `identity`, and [ADR 0003](0003-hold-identity-references-out-of-the-training-set.md)
refuses references that are training images precisely because they would measure memorisation. Studio's concept
demo chain needs proof to score this (smk762/argus-studio#280).

## Decision drivers

- One output that is one real person is the failure, even when the run's average similarity is low (smk762/argus-proof#122).
- A leak must trace back to the person, so curator's identity balance can fix it (smk762/argus-proof#122).
- Every model file a scorer loads is pinned ([ADR 0004](0004-pin-every-model-file-by-sha256.md)); the GPU is leased per
  scoring pass ([ADR 0013](0013-lease-the-gpu-per-run-and-per-scoring-pass-keep-nothing-resident.md)); an unmeasured
  axis is `None` ([ADR 0002](0002-a-scorer-that-did-not-run-reports-none-never-zero.md)).

## Considered options

1. **Compare against the training set's faces, report the worst output.** Embed every training face with the
   identity stack, group them into identities, match each output face to its nearest training face; gate the max.
2. **Reuse `identity` with the training set as references.** Rejected: it reports a per-image score where higher is
   better and aggregates by the mean, which hides the one leaking output, and ADR 0003's held-out check refuses that
   reference set by design.

## Decision

`LeakScorer` (`scoring/scorers/leak.py`) runs as a run-level block, `EvalReport.leak`, inside the scoring pass's GPU
lease with InsightFace `buffalo_l` (the identity stack, weights pinned in its provenance). The training set is the
export the held-out check and pose use, minus `references/`, sampled evenly to 1000 images. That sample is a bound:
the gate only holds over the images actually embedded, so a training identity with no image in the sample cannot
match, and each identity's image count (`cluster_size`, `largest_cluster_share`) is a count inside the sample, a
lower bound on the identity's images in the full export. `LeakReport.training` records how many images were compared
and, when the export is larger, how many it was sampled from; `training_images` is the sample size. Faces are grouped
by leader clustering at cosine 0.4. Each match names its training image relative to the export (never a host path),
its identity and that identity's image count in the sample. The gate, `AcceptanceThresholds.max_leak`, is off by
default for every category, concept runs included: a run is checked only when a person sets the ceiling, and leaving
it unset is an accepted risk while that ceiling is still a placeholder. It reads `max_similarity`, fails with the
run-level code `face_leak`, and fails a block that compared nothing. Outputs with no face pass. It runs for every
target category.

## Consequences

- Good: a concept run can be gated on memorisation, and `recommend` routes a leak to curator (an over-represented
  person) or forge (overfit).
- Bad: the clustering threshold and the gate ceiling are placeholders until a real run calibrates them. Until someone
  sets `max_leak`, concept runs pass with no leak check; that is the accepted default, not an oversight.
- Bad: sampling to 1000 images can miss a memorised person whose images fall outside the sample, and the identity
  counts a curator reads are sample counts. `training` is where the report says how much of the export was compared.
- Bad: only each image's largest face is compared; a memorised background person is missed.
- Bad: a different photo of a training person in the outputs also matches; that is the intended reading for a
  concept LoRA, but an `identity` run's outputs match their own subject by design, so `max_leak` there needs a
  higher ceiling or a training set without the subject.

## When to revisit

A real concept run whose leaky and clean outputs the ceiling can't separate; a curator export that records per-face
identity clusters proof could read instead of re-clustering.

## Sources

- smk762/argus-proof#122 "Proposal" (1); smk762/argus-studio#280 step 3.
- `src/argus_proof/scoring/scorers/leak.py`, `src/argus_proof/acceptance.py` (`_leak_checks`).
