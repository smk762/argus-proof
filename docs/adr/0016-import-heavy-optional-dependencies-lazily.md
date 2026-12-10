---
status: proposed
date: 2026-07-08
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [dependencies, packaging, scoring, ci]
---

# 0016. Import heavy optional dependencies lazily, behind extras and `is_available()`

## Context and problem

Proof's scorers, backends and tools stand on heavy packages: InsightFace and onnxruntime for identity, torch,
torchmetrics and pyiqa for quality, diffusers for in-process generation, Llama Guard through transformers for
moderation, FiftyOne for exploration (#21, #22, #32; `pyproject.toml` extras). The CLI, the server and CI need none of
them to run, and CI runs the scorer logic against fakes rather than models (#21, #22).

The thin image is the server and CLI without them, and scores phash only (#102; README "Install"). Nothing checked
that a module didn't import one of them at load until #81 listed the rule as unenforced.

## Decision drivers

- CI's `dev` extra pulls only the light dependencies; the heavy ones stay opt-in (#21, #22; `pyproject.toml`).
- A scorer whose model isn't installed must be skipped, not crash the run, and the run must say so (#20, #102).
- ImageReward pins `timm==0.6.13`, which pyiqa 0.1.16+ can't use, so the two can't share an environment (#102;
  README "Install").
- The rule had no check until the must-never table was written (#81, "Heavy adapters are lazy imports | UNENFORCED").

## Considered options

1. **One extra per heavy feature, lazy imports inside the adapter, and an `is_available()` guard the orchestrator
   checks.** Chosen (#20, #21, #22, #32).
2. Other options are not recorded.

## Decision

- **Extras.** `[score]` (phash, InsightFace, onnxruntime, torch, torchmetrics, transformers, pyiqa), `[preference]`
  (ImageReward), `[stats]`, `[opt]`, `[fiftyone]`, `[diffusers]`, `[moderation]` (`pyproject.toml`). `[score]` and
  `[preference]` are declared conflicting under `[tool.uv] conflicts`; ImageReward is not in `default_scorers()` and
  runs in its own environment through `image_reward_scorer()` (#102; README "Install").
- **Lazy and guarded.** Each adapter imports its package inside the call and reports `is_available()`; the
  orchestrator skips an unavailable scorer (#20, #21, #22). `argus-proof explore` exits 2 with an install hint when
  `[fiftyone]` is absent (#32).
- **Saying what didn't run.** `argus-proof score` warns on stderr when a default scorer is unavailable;
  `--require-scorers` exits 2 instead (#102).
- **The check.** `test_must_never::test_importing_every_module_loads_no_heavy_dependency` imports every `argus_proof`
  module in a fresh interpreter and fails if any name in `HEAVY` (torch, diffusers, transformers, accelerate,
  insightface, onnxruntime, pyiqa, torchmetrics, ImageReward, …) is in `sys.modules` (8a21d2d; `CLAUDE.md` "Must never
  happen").
- **Images.** The plain image is the thin server and CLI and scores phash only; `:<version>-score` adds `[score]` with
  CUDA torch and onnxruntime-gpu (#102; README "Install"). CI's `score-imports` job and `scripts/check_scorers.py`
  check that the resolved `[score]` set imports and its scorers report available (#102).

## Consequences

- Good: the CLI, server and CI install without torch, and a missing model degrades to a skipped scorer with a warning
  (#22, #102).
- Bad: a scorer can silently be absent from a thin install; `--require-scorers` is the guard against that (#102).
- Bad: the heavy adapters themselves are not exercised by the unit tests; the score image's smoke test is where an
  import problem shows, and it failed twice on OpenCV (`libxcb`, then a missing `cv2`) before #115 and #117 fixed it.
- Bad: ImageReward needs a second environment (#102), and its weights pinning is **UNENFORCED** (`CLAUDE.md` "Must
  never happen").

## When to revisit

If ImageReward drops its `timm==0.6.13` pin, so `[preference]` could join `[score]` (#102). Not otherwise recorded.

## Sources

- #20 (phash scorers: lazy imports, `is_available()`, the `[score]` extra).
- #21 (InsightFace behind `[score]`, not in `dev`).
- #22 (CLIPScore, pyiqa, ImageReward adapters; fake-model CI).
- #32 (`[fiftyone]`, lazy and guarded).
- #102 (`[preference]` split, `score-imports` job, `-score` image, `--require-scorers`).
- #115, #117 (score image OpenCV fixes).
- #81 and commit 8a21d2d (the must-never table and the module-load test).
- `CLAUDE.md` "Must never happen" (heavy-dependency row) and "Facts the code doesn't show" (`is_available()`-guarded
  adapters).
- README "Install"; `pyproject.toml` `[project.optional-dependencies]`, `[tool.uv]`.
- `tests/test_must_never.py`.
