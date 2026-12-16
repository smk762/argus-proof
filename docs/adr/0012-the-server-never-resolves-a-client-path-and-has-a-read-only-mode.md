---
status: proposed
date: 2026-07-08
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [server, security, read-only]
---

# 0012. The server never resolves a client path, and a read-only mode refuses every write

## Context and problem

Proof's server on :8104 backs argus-studio's `/proof` view: it stores reports, serves generated images, runs
evaluations and takes HITL reviews (#26, #38; `CLAUDE.md` "Facts the code doesn't show"). Every one of those routes
turns something from a request into a file under a fixed root, so a client-chosen path could reach outside it.

A public demo host has no GPU, and anonymous visitors there must not start GPU work or change the shared reports it
serves (#45, #46).

## Decision drivers

- The report store's `run_id` path parameter was validated against traversal from the start (#26).
- Image serving was designed with "no client paths, no traversal surface" (#38).
- A public read-only demo "shouldn't let anonymous visitors mutate the shared tape" (#46, "Scope note").
- The write guard must not buffer the NDJSON stream `POST /run/stream` returns (#47, #48).
- One shared rule for a path segment across the suite (#94;
  [cortex ADR-0003](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0003-paved-roads-for-dangerous-operations.md)).

## Considered options

1. **Address everything by id and refuse writes by method.** Chosen (#26, #38, #46).
2. **Read-only that refuses only GPU routes (`run`, `experiment`)**, as #45 asked. Not taken: #46 blocks every write,
   HITL and refine included, and notes narrowing it is "a one-line change".
3. **A hand-rolled `BaseHTTPMiddleware` guard.** Replaced by argus-cortex's pure-ASGI `WriteGuard`: the base class
   wraps streaming responses and duplicated curator's constants (#47, #48).
4. **Id checks with `re.match` and `$`.** Replaced: `$` lets a trailing newline through (#93).

## Decision

- **Ids, not paths.** Run, image and export ids are single path segments checked by argus-cortex's `fs.safe_name`
  (whole-string match, at most 128 characters) in `server/app.py` `_is_safe_id` / `_require_safe`; a bad id is a 400
  (#94, after #93's `fullmatch`). Images are served as `GET /report/{run_id}/image/{image_id}` (#38).
- **Uploads.** `POST /score` writes each upload to a temp dir as `<index>.png` through
  `evaluate.prepare_scoring_image`; the client's filename is only echoed back (#108).
- **Purge.** The devmode `/purge` routes are off by default, check `run_id`, touch only entries whose names pass the
  check, and unlink a symlinked run dir without following it (#72).
- **Read-only mode.** `ARGUS_PROOF_READ_ONLY`, `create_app(read_only=…)` or `serve --read-only` adds
  `WriteGuard(refuse=constant_refuse(...))`, which 403s every unsafe method before body validation and keeps serving
  reads; it sits inside CORS so a 403 keeps its CORS headers; `GET /health` reports `read_only` (#46, #48). It covers
  later write routes without per-route checks: `/purge` (#72), `POST /score` (#108), speech runs.

Enforced by `tests/test_server.py` (`test_get_image_rejects_traversal_ids`,
`test_ids_with_a_trailing_newline_are_refused`, `test_read_only_mode_403s_writes_but_serves_reads`,
`test_read_only_403_keeps_cors_headers`, `test_purge_unlinks_a_symlinked_run_dir_without_following_it`,
`test_purge_refused_in_read_only_mode`), `tests/test_score_endpoint.py`
(`test_an_upload_filename_is_echoed_never_used_as_a_path`, `test_read_only_refuses_score`) and
`tests/test_speech_run_stream.py::test_the_read_only_mode_refuses_a_speech_run` (`CLAUDE.md` "Must never happen").

## Consequences

- Good: a new write route is refused in read-only mode with no extra code (#46).
- Good: proof and curator share one write guard and one id rule (#48, #94).
- Bad: read-only also blocks HITL and refine, which spend no GPU; the UI shows review as display-only (#46).
- Bad: a mistyped `ARGUS_PROOF_READ_ONLY` resolves off, with a warning (#48). Since argus-cortex 0.21 it stops the
  server at start instead.

## When to revisit

Not recorded.

## Sources

- #26 (report store; `run_id` traversal guard); #38 (id-addressed image serving).
- #45, #46 (read-only mode; scope note); #47, #48 (shared `WriteGuard`, smk762/argus-cortex#9).
- #93 (`fullmatch`); #94 (`fs.safe_name`); #108 (`POST /score` uploads); #72 (devmode purge).
- `src/argus_proof/server/app.py`; `src/argus_proof/evaluate.py` `prepare_scoring_image`.
- `CLAUDE.md` "Must never happen" (the client-path and read-only rows).
- [cortex ADR-0003](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0003-paved-roads-for-dangerous-operations.md).
