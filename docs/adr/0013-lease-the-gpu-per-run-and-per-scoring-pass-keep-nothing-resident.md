---
status: proposed
date: 2026-11-16
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [gpu, leases, iris, cortex]
---

# 0013. Lease the GPU per run and per scoring pass; keep nothing resident

## Context and problem

argus-iris is the suite's GPU lease broker: it decides whether a GPU job may start, on which node, and what must be
unloaded first (#79). Proof uses the GPU to render a sample grid (through ComfyUI or in-process diffusers) and to score
it (InsightFace, DINOv2, CLIP-IQA in its own process) (#83, #107). The first leasing covered generation only; scoring
"used the GPU without a lease, which broke the suite rule 'don't assume the GPU is free'" (#107).

## Decision drivers

- The suite contract: leases through argus-cortex's coordinator, with a committed `gpu-tenant.yaml` validated by
  cortex's `TenantManifest` (#79;
  [cortex ADR-0004](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0004-share-the-gpu-through-one-lease-contract.md)).
- A run must not move hosts mid-grid: "the manifest hashed one set of model files" (#83).
- The broker must see a failed run as failed, not `ok` (#83).
- The broker's self-registration needs the tenant from startup (#151).

## Considered options

1. **One `batch` lease per generation run, and one `score` lease per scoring pass with models freed inside it.**
   Chosen (#83, #107).
2. **Lease generation only; scoring and moderation stay unleased.** The state #83 shipped ("Not done"); #107 added the
   `score` lease because it broke the suite rule.

## Decision

- **Generation.** `gpu.SeedLeases` takes one preemptible `batch` lease per run: kind `generate` on `comfyui`, or
  `generate-local` on `in-process` for diffusers; `a1111` and `remote` take none (#83). Between seeds,
  `should_yield()` releases and re-queues pinned to the first grant's node (#83). Model hashing happens before the
  lease, so a missing model costs no queue time; a lease error becomes a `BackendError` (#83).
- **Scoring.** `gpu.score_lease()` wraps `evaluate.score_images` in one non-preemptible `score` lease, `interactive`
  from the CLI and `batch` inside `/run/stream`, taken only when an available scorer has `uses_gpu = True` (#107).
  `scorers._util.release_models()` unloads each scorer, collects garbage and empties the CUDA cache inside the lease,
  in a `finally` (#107). Safety and pose are HTTP services and take no proof lease (#107; `CLAUDE.md` "Facts the code
  doesn't show").
- **Speech.** One preemptible `batch` lease per run, `speak-xtts` (target `xtts`) or `speak-qwen` (target `tts`),
  yielding between utterances on the same node; work goes only to the configured echo URL (#131). `speak-qwen` is
  5800 MiB, Qwen's measured process peak of 5692 MiB on long cloned utterances on an RTX 4060 (#143, #146).
- **Nothing resident.** `gpu-tenant.yaml` declares `residents: []`; `score` has `model_mb: 0` (#107). Its 2500 MiB is
  the whole pass's measured 1872 MiB peak on an RTX 3090, InsightFace on CUDA included, rounded up (#109; it was
  3500 MiB, 1399 measured for the torch scorers plus 1500 estimated for InsightFace, #107).
- **Registration.** `argus-proof serve` registers the tenant with the broker at startup through cortex's
  `aregistered`, given `ARGUS_GPU_BROKER_URL`; a read-only server does not register, and an unreachable broker does
  not stop startup (#151).

`tests/test_gpu.py` keeps `gpu.py` and `gpu-tenant.yaml` in step and covers the `CLAUDE.md` rows:
`test_scoring_holds_one_interactive_score_lease_and_frees_the_models_inside_it`,
`test_a_failed_scoring_pass_frees_the_models_and_reports_the_lease_failed`,
`test_run_stream_scores_under_a_batch_lease`, `test_a_failed_seed_is_reported_to_the_broker_as_failed`,
`test_a_yield_releases_and_requeues_on_the_same_node`. `tests/test_iris_registration.py` covers startup registration.

## Consequences

- Good: the broker accounts for all of proof's GPU work, and the card goes back clean even when a pass fails (#107).
- Bad: each scoring pass reloads its models, "a few seconds" (#107).
- Bad: the InsightFace share of `score` is an estimate; it could not be measured because onnxruntime-gpu found no
  CUDA 12 libraries in the local image (#107). The broker's learned p95 is expected to correct it (#107).
- Bad: Llama Guard moderation was named as unleased GPU work in #83 ("Not done"), and `moderation.py` still takes no
  lease. No open issue was found for it.

## When to revisit

When the broker's learned p95 per kind disagrees with the declared figures (#107; `gpu-tenant.yaml` header). Not
otherwise recorded.

## Sources

- #79, #83 (broker, `gpu-tenant.yaml`, `SeedLeases`, same-node re-queue, failed runs).
- #107 (the `score` lease, model freeing, `residents: []`, the 3500 MiB figure).
- #131 (speech leases); #143, #146 (`speak-qwen` sizing); #151 (registration at startup).
- `src/argus_proof/gpu.py`; `gpu-tenant.yaml`; `tests/test_gpu.py`; `tests/test_iris_registration.py`.
- `CLAUDE.md` "Must never happen" (GPU rows), "Facts the code doesn't show".
- [cortex ADR-0004](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0004-share-the-gpu-through-one-lease-contract.md).
- Related: [ADR-0011](0011-swap-generation-backends-by-config-behind-genbackend.md),
  [ADR-0014](0014-take-pose-from-argus-puppet-and-never-let-it-fail-a-run.md),
  [ADR-0015](0015-speak-through-argus-echo-with-per-run-clones-and-pinned-weights.md).
