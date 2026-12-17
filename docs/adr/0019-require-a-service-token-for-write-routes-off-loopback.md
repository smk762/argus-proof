---
status: proposed
date: 2026-12-16
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [server, security, deployment]
---

# 0019. Require a service token for write routes off loopback

## Context and problem

Proof's server takes writes that spend GPU time (`POST /run/stream`, `POST /score`), change the evaluation record
(`PUT /report/{run_id}`, HITL, refine) and, in devmode, delete runs (`/purge`). `serve` binds loopback by default, but
`--host` can widen it and the Docker image binds `0.0.0.0`. Before this record nothing but CORS and the cross-site
`Origin` guard (#210, #214) stood in front of those routes, and neither stops a non-browser client on the network
(audit packs `pack-argus-proof-2619ffa1d6`, `pack-argus-proof-e47ff82ceb`, `pack-argus-proof-97b9f3074b`).

The suite already decided how a service closes this: argus-cortex ADR-0012, adopted by argus-lens (ADR-0020),
argus-curator (ADR 0014) and argus-forge (ADR-0011).

## Decision drivers

- A write-capable API reachable from the network with no credential (the audit packs above).
- One implementation of the token check across the suite (cortex ADR-0012 "Decision drivers").
- A plain `argus-proof serve` on a laptop must keep working with no setup (cortex ADR-0012, option 3 rejected).
- The public read-only demo sets no token and must keep answering `403` to writes, not `503` (ADR 0012).

## Considered options

1. **Adopt cortex's `server.api_token`** as one app-wide dependency, open without a token only on a loopback bind.
   Chosen: it is the suite's paved road (cortex ADR-0012).
2. **Refuse to start off loopback without a token.** Rejected in cortex ADR-0012 (option 4): a started service still
   answers `/health` to the GPU broker, and the `503` names the variable to set.
3. **CORS and the cross-site guard alone.** Rejected: they gate browsers, not curl or another host.

## Decision

- `server/app.py` `create_app(..., open_without_token=False)` adds `Depends(api_token(API_TOKEN_ENV, ...))` to the
  app. `API_TOKEN_ENV` is `argus_cortex.peers.peer_token_env("proof")`, `ARGUS_PROOF_API_TOKEN`. Every request that
  isn't `GET`, `HEAD` or `OPTIONS` needs `Authorization: Bearer <token>`: missing or wrong is `401`; unset is `503`
  unless *open_without_token*. No route is exempt. An embedder is closed by default.
- `cli.py` `serve` passes `open_without_token=is_loopback_host(--host)` and warns off loopback when the token is unset.
- The read-only and cross-site `WriteGuard`s are middleware, so they answer (`403`) before the token is checked.
- `GET /health` reports `api_token_required`.
- Reads stay open, `GET /run/{run_id}/stream` (re-attach) included: a watcher needs no token, and the `X-Run-Id`
  header a write answers with stays readable to CORS clients.

Checked by `tests/test_api_token.py` (INVARIANTS.md row).

## Consequences

- Good: a proof bound off loopback, the Docker image included, runs no write for a caller without the token.
- Good: one suite-file line configures proof and, once they read it, its callers.
- Bad: breaking for operators: a Docker deployment that takes writes must set `ARGUS_PROOF_API_TOKEN`, and its
  callers (argus-studio's `/proof` view, argus-mint's `POST /score` and `POST /run/stream`) must send it. Neither does
  yet (argus-mint deliberately sends proof no token), so their writes fail against a proof that requires one until
  they change; a caller on plain `http://` to a non-loopback host also needs that host in `ARGUS_PLAIN_HTTP_KEY_HOSTS`.
- Bad: a loopback-bound proof behind a same-host proxy looks loopback; set the token there (cortex ADR-0012).

## When to revisit

When cortex ADR-0012 is superseded, or proof gains a route that needs its own credential (an `/admin` route).

## Sources

- argus-cortex ADR-0012, `argus_cortex.server.api_token`; argus-curator commit 610c5f0 (the same adoption).
- Audit packs `pack-argus-proof-2619ffa1d6`, `pack-argus-proof-e47ff82ceb`, `pack-argus-proof-97b9f3074b`.
- #210, #214 (CORS localhost default, cross-site write refusal); ADR 0012 (read-only mode).
