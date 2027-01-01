---
status: proposed
date: 2026-07-08
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [archive, storage, wire, hitl]
---

# 0006. Archive rejects as metadata keyed by `(run_id, seed)`; never keep their images

## Context and problem

A reviewed run leaves rejected images behind. Their analysis is useful: "the reject metadata is the most useful signal
for diagnosing failure modes and could later train an auto-classifier to cut HITL load" (#9). The images themselves
are unwanted imagery, and keeping them costs storage (#9, "What").

#9 calls dropping the image and thumbnail an "explicit product decision". The record still has to be traceable to the
exact config that produced it (#9, "Scope").

## Decision drivers

- Keep the analytical value of a reject without retaining its pixels (#9).
- Every record must join back to its run, so a reject is traceable without the image (#9, "Scope").
- A run is reproducible from its `RunManifest`, which pins every model file by SHA256 and carries the seed-set (#1,
  #15; see [ADR-0004](0004-pin-every-model-file-by-sha256.md)).

## Considered options

1. **Metadata-only `RejectArchive` records keyed by `(run_id, seed)`, with the run's `RunManifest` embedded.** Chosen
   (#1, #15, #23).
2. **Keep the rejected images or thumbnails.** Rejected by #9 as an explicit product decision; its reasoning is lean
   storage and not retaining unwanted imagery.

## Decision

- `RejectRecord` has `run_id`, `seed`, `metrics`, `hitl_rating`, `reasons` and `rater_id`, and deliberately no path,
  thumbnail or image field. The seed plus the run's `RunManifest` reconstructs the image on demand
  (`src/argus_proof/models.py`, `RejectRecord`; #15).
- `RejectArchive.manifests`, keyed by `run_id`, embeds the full generation params, so the archive is self-describing
  (`models.py`, `RejectArchive`; #15).
- `archive.build_reject_archive` turns an `EvalReport`'s rejected images (`passed is False`) into a `RejectArchive`.
  `archive.archive_run` writes `manifest.json`, `eval_report.json`, `passing_images.zip` and `reject_archive.json`;
  with `blank_slate=True` it deletes the loose images it archived and leaves pending ones (`passed is None`) in place
  (#23). The layout has no version of its own: each JSON
  file carries its `proof_version`. An `ARCHIVE_VERSION` constant (#23) was never written or read, and was removed
  (#300).
- Passing images are kept, zipped, as the hand-off to training (#9, #23; `archive.py` module docstring).
- Enforced by `tests/test_models.py::test_reject_archive_carries_zero_image_references`,
  `test_reject_record_keys_image_by_seed_not_path` and `tests/test_archive.py::test_reject_archive_has_zero_image_references`
  (`CLAUDE.md` "Must never happen").

## Consequences

- Good: a reviewed run shrinks to JSON plus a zip of the passing images, and a reject still traces to its config (#9,
  #23).
- Good: the zero-image rule is a test over the serialised archive, which bans `image_id`, `path`, `thumbnail` and
  image suffixes anywhere in it (`tests/test_models.py`).
- Bad: seeing a rejected image again means regenerating it from the manifest, which needs the pinned model files and
  a backend. The cost of that is not recorded.
- Bad: with `blank_slate`, the zip is the only copy of a passing image. Re-archiving once rebuilt the zip from disk
  and lost earlier images; #96 made it append instead. Later fixes reconcile the zip with changed verdicts: an image
  flipped to rejected leaves the zip, and one sent back to pending is restored (a94fffb; `archive.py` docstring).

## When to revisit

Not recorded. #9 names a later auto-classifier trained on reject metadata as a use, not as a trigger to keep images.

## Sources

- #1 and #15 (`RejectArchive` defined with zero image references by construction).
- #9 and #23 (the explicit product decision; `archive.py`, `blank_slate`) and #300 (`ARCHIVE_VERSION` removed).
- #96 (re-archiving keeps earlier passing images).
- Commit a94fffb (zip reconciled with changed verdicts).
- `src/argus_proof/models.py` (`RejectRecord`, `RejectArchive`) and `src/argus_proof/archive.py`.
- `CLAUDE.md` "Must never happen", the `RejectArchive`/`RejectRecord` row.
