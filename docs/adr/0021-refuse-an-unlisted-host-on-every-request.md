---
status: proposed
date: 2026-12-31
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [security, server, dns-rebinding]
---

# 0021. Refuse an unlisted Host on every request, and trust proof's own service names

## Context and problem

Proof's write guards check the unsafe methods only, and its reads need no token. A page loaded from a DNS name rebound to
proof's address is same-origin with it, so it could read every report, its images and the model list.

argus-cortex has `HostGuard` for this (its ADR-0016). On its own it accepts an IP address, `localhost` and listed names.
argus-studio's compose file reaches proof at `argus-proof:8104` and doesn't list that name.

## Decision drivers

- Reads need the same protection as writes (argus-cortex ADR-0016).
- The suite's compose deployments must keep working when they raise proof's image.

## Considered options

1. **`HostGuard`, trusting `ARGUS_PROOF_TRUSTED_HOSTS` plus `proof` and `argus-proof`.** Chosen; argus-puppet does the
   same (its ADR-0014).
2. **`HostGuard` with the listed names only.** Rejected: argus-studio would get `403` until it was configured.

## Decision

`create_app` adds `HostGuard` with the configured trusted hosts and `OWN_HOSTS`. The two built-in names are trusted for
the `Host` check only, not by `cross_site_refuse`. It applies in
read-only mode too, where a public demo behind a proxy lists the proxy's domain.

## Consequences

- Good: a rebound public name reads nothing. A single-label name has no public DNS record to rebind.
- Bad: a caller that uses another name (a machine name, a proxy's name, `host.docker.internal`, a generated container
  name) gets `403` until it is listed. The release note says so.
- Bad: a local resolver can answer for `proof` or `argus-proof`, and both are trusted outside a container network too.

## When to revisit

When cortex's `HostGuard` learns a service's own peer name by itself.

## Sources

- argus-cortex#447; argus-cortex ADR-0016; argus-puppet ADR-0014.
- argus-studio `compose.yaml`; argus-halo `stack/demo/Caddyfile`, which passes its public domain on to proof.
