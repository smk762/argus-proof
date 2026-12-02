---
status: proposed
date: 2026-11-22
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [speech, boundaries, reproducibility, held-out, wire]
---

# 0015. Speak through argus-echo over HTTP, with per-run clones, pinned weights and speaker-disjoint references

## Context and problem

Proof generates image grids through diffusion backends. To evaluate a voice fine-tune it needs a grid of utterances
instead: every prompt, in every held-out reference voice, at every seed (#118). Text-to-speech is argus-echo's
capability, and the engine that clones voices for the suite is echo's decision (XTTS-v2, with Qwen3-TTS as the
fallback; smk762/argus-echo#51).

Echo is a shared resident: another client can load a different checkpoint while proof runs, and an earlier crashed
run can leave a clone behind (#131). And as with face references, a reference voice whose speaker was in training measures memorisation, not
transfer (#118; [ADR-0003](0003-hold-identity-references-out-of-the-training-set.md)).

## Decision drivers

- The `argus-echo` package pins `argus-cortex<0.10`, so it can't be a dependency of proof (#131; `CLAUDE.md` "Must
  never happen").
- The `RunManifest` must reconstruct the run: checkpoint, engine image, each reference clip's hash, seeds and prompts
  ([ADR-0004](0004-pin-every-model-file-by-sha256.md); #118).
- No reference voice may stay stored in echo after a run (#131).
- Requests go only to the configured host; echo's `/synthesise` returns a URL on its storage host, which that rule
  wouldn't allow (#131).
- Echo is a resident, so proof's lease asks for generation and iris decides where it runs (#118).

## Considered options

1. **`EchoBackend` / `EchoClient` speaking echo's HTTP API, `/synthesise/stream` per utterance.** Chosen (#131).
2. **Echo's non-streaming `/synthesise`.** Not used: it hands back a URL on echo's storage host (#131).
3. **Refusing trained speakers by speaker-embedding similarity.** Asked for in #118; left as the agreed follow-up
   (WeSpeaker ECAPA) (#132, #133).

## Decision

- **Run** (`backends/echo.py`, #131). `GET /health` checks the engine (`ECHO_ENGINE_NAMES` maps proof's names to
  echo's, #136) and records the image, with `image.runtime` from echo 0.3.0 (#139). `POST /admin/load` selects the
  run's checkpoint; the previous selection is restored at the end. The admin token is `PROOF_ECHO_ADMIN_TOKEN`, else
  the suite-wide `ARGUS_ECHO_ADMIN_TOKEN` (#170, #175).
- **Clones.** One clone per reference per run, id `proof-<sha12(run_id)>-r<n>`, deleted when the run ends, failed
  runs and refused leases included; a leftover with the same id is replaced (#131).
- **Weights.** The first clip's `X-Echo-Weights` fingerprint is pinned in the `SpeechRunManifest` with the files
  `/health` lists, and proof recomputes it. A later clip with another fingerprint fails the run. On Qwen only the
  `base` slot is pinned (#131). When `/health` doesn't report the selection, the requested checkpoint is loaded
  anyway, and a first clip whose `X-Echo-Checkpoint` names another checkpoint fails the run (#158).
- **Host.** Only `PROOF_ECHO_URL` (or the engine's suite-wide URL,
  [ADR-0017](0017-find-services-through-cortex-peer-urls.md)), no redirects, never a URL a grant names (#131).
- **References** (`speech.py`, #132). `check_speakers_disjoint` refuses a reference sharing a corpus
  `speaker_label`, a `speaker_cluster`, or an identical clip by SHA256 with the training export. `/run/stream` runs it
  before echo is touched (#133).
- **GPU.** One preemptible `batch` lease per run: `speak-xtts` on `xtts`, `speak-qwen` on `tts`, iris's engine names
  ([ADR-0013](0013-lease-the-gpu-per-run-and-per-scoring-pass-keep-nothing-resident.md); #131).

## Consequences

- Good: each rule has a test: `test_must_never::test_argus_echo_is_reached_over_http_only`;
  `test_echo_backend::test_every_clone_is_deleted_when_the_run_ends`,
  `::test_a_failed_run_still_deletes_its_clones_and_restores_the_checkpoint`, `::test_weights_that_change_mid_run_fail_it`,
  `::test_a_redirect_is_not_followed`; `test_speech_run_stream::test_a_reference_whose_speaker_trained_is_refused_before_echo_is_touched`
  (`CLAUDE.md` "Must never happen").
- Good: two runs at one seed gave byte-identical audio on a real echo XTTS 0.2.0 (#136).
- Bad: proof's fake echo shared two wrong assumptions with proof (engine names, clone id), so v0.7.0 failed against
  a real echo until #136.
- Bad: cluster ids compare only within one curator scan, so exports from two scans can be refused falsely (#132).
- Bad: a different recording of a training speaker with no label or cluster in common is **UNENFORCED** (`CLAUDE.md`
  "Must never happen"; #132).
- Bad: no speech `EvalReport` yet: scorers are #119, listening tests #120 (#133).

## When to revisit

When the speaker-embedding check lands (#132), when #119 adds speech scorers, or if XTTS-v2's non-commercial licence
moves the suite to Qwen3-TTS (smk762/argus-echo#51).

## Sources

- #118 (scope), #130 (cortex 0.13 for the speech taxonomy), #131 (backend), #132 (speaker check), #133
  (`/run/stream`), #134 (stack merge), #136 (real echo 0.2.0), #139 (`image.runtime`), #158 (checkpoint
  enforcement), #170 / #175 (admin token), #119, #120.
- smk762/argus-echo#51 (cloning engine).
- `CLAUDE.md` "Must never happen" (speech and echo rows) and "Facts the code doesn't show" (speech).
- README "Speech generation (argus-echo)".
- `src/argus_proof/backends/echo.py`, `src/argus_proof/speech.py`, `tests/test_echo_backend.py`,
  `tests/test_speech_export.py`, `tests/test_speech_run_stream.py`.
