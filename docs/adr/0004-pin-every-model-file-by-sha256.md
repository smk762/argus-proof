---
status: proposed
date: 2026-07-08
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [reproducibility, provenance, wire, backends]
---

# 0004. Pin every model file by SHA256, never by name alone

## Context and problem

A proof run has to reconstruct exactly: the `RunManifest` is meant to say which weights made the images (#15). A file
name doesn't do that. Swapping a file on the ComfyUI host behind the same name changes the images while a name-only
manifest stays the same (#77).

The same holds for scoring. A report whose scorer provenance records only a model name can't be tied to the weights
that produced its scores (#105).

## Decision drivers

- #15's acceptance: "a `RunManifest` fully reconstructs a run".
- The packaged Flux template loaded its T5, CLIP-L and VAE by hard-coded name, so a Flux manifest couldn't tell an
  fp8 T5 from an fp16 one (#77).
- Any literal file name in a user's own template has the same gap (#77).
- Probing scorer availability (`GET /scorers`) must not hash or download weights (#104; #127).

## Considered options

For the Flux gap (#77, decided in #86):

1. **A named, ordered `text_encoders` list filled into `$text_encoder`, `$text_encoder_2`, … slots.** Chosen: an
   ordered list already covers SD3.5's three encoders (#86).
2. **A generic `extra_models` map keyed by slot.** Not taken, for that reason (#86).
3. **Pin only what the packaged templates load.** Not taken alone: proof also refuses any template whose loader names
   a file literally. It is a heuristic that errs strict (#86).

Other options for the general rule: Not recorded.

## Decision

Generation: `RunManifest` records the base checkpoint, VAE, each text encoder and each LoRA as a `ModelRef` with a
`sha256` matching `^[0-9a-f]{64}$` (`models.Sha256`; #15, #86). `backends/base.build_local_manifest` hashes each
resolved file (streamed and process-cached in `hashing.py`, #16); a missing file fails before any submit (#86). The
remote backend's `_check_matches_spec` compares the returned manifest with the spec, text encoders included (#86).

Templates: every model file a graph loads must come from a run slot. `backends/workflow.render_workflow` refuses a
loader input matching `_MODEL_INPUT_RE` (`ckpt_name`, `vae_name`, `clip_nameN`, `unet_name`, …; not `sampler_name`)
that names a file literally, and refuses template slots and spec lists that don't match one for one (#16, #86).

Scoring: `ScorerProvenance.model_file` pins the weights a scorer loaded, and `extra_files` pins the others it loaded
beside them (#104, #127). DINOv2 likeness pins its `model.safetensors`; identity pins the ArcFace recogniser, with the
face detector in `extra_files`; CLIPScore pins its CLIP checkpoint; pyiqa pins every file it fetched (#104, #127).
Pins are computed only after a load, and a scorer that loaded but can't find its files logs `*.weights_unpinned`
(#127). Scorer weights live in `EvalReport.scorers`, not in `RunManifest`, which describes generation only (#104).

Each new pinned field was an additive wire change: 1.5 for text encoders (#86), 1.8 for `model_file` (#104), 1.13
for `extra_files` (#127) ([ADR-0005](0005-version-the-wire-apart-from-the-package.md)). The ComfyUI, diffusers
and A1111 backends all build their manifest through `build_local_manifest`; the remote backend checks the manifest it
receives (`src/argus_proof/backends/`;
[ADR-0011](0011-swap-generation-backends-by-config-behind-genbackend.md)).

## Consequences

- Good: changing any pinned file on disk changes the manifest
  (`test_backends::test_a_flux_manifest_pins_its_text_encoders_and_vae`, #86; `CLAUDE.md` "Must never happen").
- Good: `argus-proof run --vae` was silently dropped before #86; it now reaches the spec (#86).
- Bad: a user template with a hard-coded file must add a slot before it runs (#86).
- Bad: ImageReward pins nothing. It runs in its own environment and isn't a default scorer; CLAUDE.md marks it
  **UNENFORCED** (#127; `CLAUDE.md` "Must never happen").
- Bad: the pins rely on resolving files from a local dir or the Hugging Face cache; pyiqa keeps no record, so its
  fetch helpers are wrapped during one load (#127).

## When to revisit

Not recorded.

## Sources

- smk762/argus-proof#15 (`RunManifest` with SHA256-validated checkpoint, VAE and LoRA refs).
- smk762/argus-proof#16 (ComfyUI adapter, `hashing.py`, LoRA slots one for one).
- smk762/argus-proof#77, #86 (Flux text encoders and VAE pinned; literal loader names refused; field-shape choice).
- smk762/argus-proof#104 (`ScorerProvenance.model_file`, pinned after load).
- smk762/argus-proof#105, #127 (InsightFace, CLIPScore and pyiqa pins; `extra_files`; the ImageReward gap).
- Commit e3649ea (CLAUDE.md lists SHA256-pinned manifests as an invariant).
- `CLAUDE.md` "Must never happen" (the manifest, scorer-weights and literal-template rows); `README.md` "Generation
  backend", "Scoring".
- `src/argus_proof/backends/base.py`, `src/argus_proof/backends/workflow.py`, `src/argus_proof/scoring/scorers/_util.py`.
