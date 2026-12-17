# CLAUDE.md — argus-proof

This file holds only what no check catches. Rules a check enforces are in [INVARIANTS.md](INVARIANTS.md): a failing
test there names its row. Decisions and their reasons are in [docs/adr/](docs/adr/README.md); read the relevant one
before reversing a decision, and record a changed decision as a new ADR that supersedes the old. How a module works is
in its docstring. Human-facing usage is in [README.md](README.md), which is the source of truth for behaviour.

## What this is

The **post-training evaluation/optimisation** stage — it closes the suite loop: generate a sample grid from a trained LoRA, score it against the curated dataset it was trained from, and emit a pass/fail verdict that feeds back to curation, captioning, and training.

```
argus-quarry -> argus-curator -> argus-lens -> argus-forge -> your trainer -> argus-proof
  acquire        curate/export    caption       configs        LoRA           evaluate + optimise
```

## Argus suite
<!-- argus-suite: keep this block; argus-ci checks for it -->
This repo is part of the Argus suite. The suite map below lists every sibling and what it owns; check it before
building something a sibling may already do. **On every release, update this repo's row and capabilities in
argus-cortex's SUITE.md** (a PR to argus-cortex in the same release).

@../argus-core/SUITE.md

Not checked out? Read https://github.com/smk762/argus-cortex/blob/main/SUITE.md

## Must never happen (gaps)

Rows no check fully covers yet; they need a check, not more prose. The rest of the table is in
[INVARIANTS.md](INVARIANTS.md). When a gap closes, move its row there with its first cell unchanged. A rule about code
shape (a banned import or API) can live in argus-ci's suite-rules catalogue instead of a test here.

| Never | Enforced by |
|---|---|
| A scorer reports a made-up `0.0` for an axis that didn't run, instead of `None` | **Partial**: `test_scoring::test_unavailable_scorer_is_skipped`, `test_scorers_identity::test_no_references_returns_none`, `test_scorers_identity::test_references_without_a_face_return_none_not_zero`, `test_evaluate::test_a_non_face_run_leaves_arcface_identity_none`, `test_scorers_likeness::test_no_references_returns_none_not_zero`, `test_scorers_safety::test_no_detector_can_score_returns_none`, `test_scorers_pose::test_pose_never_fabricates_a_zero` (puppet's 0-by-convention values read `None`), `test_scorers_pose::test_puppet_down_never_fails_the_run`, `test_scorers_leak::test_no_face_in_the_training_set_is_none_never_zero`, `test_scorers_leak::test_no_face_in_the_outputs_is_none_never_zero`, `test_scorers_leak::test_no_training_export_measures_nothing_and_says_why` |
| Speech references whose speaker is in the training set (they measure memorisation) | Shared corpus speaker label, shared speaker cluster, or an identical clip by SHA256: `test_speech_export::test_a_reference_whose_speaker_trained_is_refused`, `test_speech_export::test_a_reference_whose_cluster_trained_is_refused_with_the_scan_hint`, `test_speech_export::test_a_reference_that_is_a_training_clip_under_another_name_is_refused`. Refused by `/run/stream` before echo is called: `test_speech_run_stream::test_a_reference_whose_speaker_trained_is_refused_before_echo_is_touched`. A different recording of a training speaker with no label or cluster in common: **UNENFORCED** (speaker-embedding similarity is the follow-up) |
| A scorer's loaded weights left unpinned in its provenance (`ScorerProvenance.model_file`, then `extra_files`) | `test_scorers_likeness::test_dinov2_pins_the_file_it_loaded_by_sha256`, `test_scorers_identity::test_insightface_pins_the_recogniser_and_the_detector_it_loaded`, `test_scorers_quality::test_clip_score_pins_the_checkpoint_it_loaded`, `test_scorers_quality::test_pyiqa_pins_every_weights_file_it_fetched`, `test_scorers_leak::test_provenance_pins_the_weights_the_embedder_loaded`. ImageReward (own environment, not a default scorer): **UNENFORCED** |
| Identity references that overlap the training set (they measure memorisation) | Exact copies: `test_evaluate::test_a_reference_that_is_a_training_image_is_refused`, `test_evaluate::test_scoring_refuses_overlapping_references`, `test_server::test_run_stream_refuses_references_that_are_training_images`, `test_scorers_likeness::test_likeness_references_that_are_training_images_are_refused`, `test_score_endpoint::test_references_that_are_training_images_are_refused_before_scoring` (identity and likeness share the reference set and the check). Resized or re-encoded copies (pHash, `[score]`): `test_evaluate::test_a_resized_or_reencoded_training_image_is_refused`. A crop of a training image: **UNENFORCED** (pHash can't tell a crop from an unrelated photo; the report's `held-out-references` row says which check ran) |

## Facts the code doesn't show

- Reuse argus-cortex for shared code (taxonomy, wire-schema tooling, the write guard, env flags, peer URLs, the
  NudeNet client, GPU leases) instead of re-implementing it.
- The quality scorers' `lo`/`hi` bounds are placeholders, not calibrated; don't read a quality score as more than a
  ranking until they are.
- Scaffolded from `argus-pkg-template`: `copier update` pulls tooling changes. The version comes from git tags
  (`hatch-vcs`; `_version.py` is generated, never edit it).

## Commands

`make install|test|lint|format`. `argus-proof schema` regenerates `schema/proof-wire.schema.json` after a `models.py`
change; `argus-proof schema --check` is what CI runs.

## Branches

`dev` is the default branch and the base for every PR. Cut feature branches from `origin/dev` and bring them up to date by merging `origin/dev`, never `main`. Never open a PR against `main` or push work to it directly: `main` must never be ahead of `dev`. A release fast-forwards `main` to a `dev` commit that passed CI (`git push origin origin/dev:main`), then tags it. If `main` is protected and needs a PR, merge the release PR, then immediately merge `main` back into `dev` so the merge commit is not left on `main` alone.
