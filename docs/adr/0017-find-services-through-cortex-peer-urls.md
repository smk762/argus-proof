---
status: proposed
date: 2026-11-23
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [config, peers, suite-settings]
---

# 0017. Find services through cortex's `peer_url`: proof's variable first, a malformed URL is an error

## Context and problem

Proof calls four kinds of service: NudeNet for the safety scorer, argus-puppet for pose, ComfyUI for generation and
argus-echo for speech. Each had only proof's own variable (`PROOF_NUDENET_URL`, `PROOF_PUPPET_URL`,
`COMFYUI_BASE_URL`, `PROOF_ECHO_URL`). argus-cortex 0.16 added a suite settings file and suite-wide `ARGUS_<PEER>_URL`
names, so one service can be configured once for every Argus service on a host (#152; smk762/argus-cortex#209,
smk762/argus-cortex#212).

Before this, a set but malformed URL was read as "not configured": `PROOF_NUDENET_URL=ftp://...` left the safety
scorer off silently, and a bad `PROOF_PUPPET_URL` left pose off with only a warning (#152, "Behaviour change to
review").

## Decision drivers

- Existing configuration keeps working: proof's own variable still wins (#152).
- A typo must not read as "safety scorer not configured" (README "Suite settings, service URLs and health"; #152).
- An error names the variable, never the value (#152; README "Suite settings, service URLs and health").
- Reuse argus-cortex for shared code rather than re-implement it (`CLAUDE.md` "Facts the code doesn't show"; cortex
  [ADR-0002](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0002-share-code-through-cortex-and-talk-over-http.md)).

## Considered options

1. **`argus_cortex.peers.peer_url`: proof's variable, then the suite-wide name; `off` opts out; malformed raises.**
   Chosen (#152).
2. **`discover=True` (asking the suite directory).** Not used (#152, "Skipped"). Why is not recorded.

## Decision

- **Precedence.** Every service URL goes through `peer_url`: proof's variable, then `ARGUS_<PEER>_URL`. Peers are
  `nudenet`, `puppet`, `comfyui`, and for echo the run's engine through `backends/echo.ECHO_PEERS` (`xtts` for XTTS-v2,
  `tts` for Qwen3-TTS, argus-iris's engine names and the targets of proof's `speak-*` leases) (#152; README "Suite
  settings, service URLs and health").
- **Unset** means not configured, with the old behaviour: safety skipped, no pose block, ComfyUI on
  `http://127.0.0.1:8188`, a speech run a `503` (#152).
- **`off`** in proof's variable turns the service off for proof, whatever the suite file says (README "Suite
  settings, service URLs and health"; `test_scorers_safety`, `test_scorers_pose`).
- **Malformed** raises `PeerRefused`. `create_app` calls `evaluate.check_peer_urls()`, so `argus-proof serve` won't
  start and a CLI run stops. Code never catches it into "unavailable" (#152; `CLAUDE.md` "Facts the code doesn't
  show"). An audit finding asking for exactly that was closed as wontfix (#158).
- **Suite file.** The CLI calls `settings.apply()`, so values proof reads from `os.environ` (`HF_TOKEN` among them)
  can come from the suite file; the environment and proof's `.env` still win (#152; README). Echo's admin token is
  read with `argus_cortex.settings.get`: `PROOF_ECHO_ADMIN_TOKEN`, else `ARGUS_ECHO_ADMIN_TOKEN` (#170, #175).
- **Tests** never read a suite file: `tests/conftest.py` sets `ARGUS_ENV_FILE=off` and clears every peer and token
  variable (#152, #175; `CLAUDE.md` "Facts the code doesn't show").

## Consequences

- Good: one suite-wide URL configures every service that calls that server (#152).
- Good: the fallback and the refusal are tested per peer
  (`test_scorers_safety::test_the_suite_wide_nudenet_url_is_the_fallback_and_proofs_own_wins`,
  `::test_a_malformed_nudenet_url_is_refused_not_read_as_unconfigured`,
  `test_scorers_pose::test_the_suite_wide_puppet_url_is_the_fallback_and_proofs_own_wins`,
  `test_echo_backend::test_from_env_falls_back_to_the_engines_suite_wide_url`,
  `test_evaluate::test_the_comfyui_url_is_proofs_own_then_the_suite_wide_one_then_loopback`,
  `test_server::test_a_malformed_peer_url_stops_the_server_at_startup`).
- Bad: behaviour change: a malformed URL that used to skip a scorer now stops the server or the CLI run (#152).
- Bad: proof ships no compose file, so the compose labels and the suite-file mount are documented in the README for
  whoever runs it; the mount is filed in argus-studio (#152, #170).

## When to revisit

If proof adopts `discover=True` (#152, "Skipped"). Not otherwise recorded.

## Sources

- #152 (adopting cortex 0.16: peers, suite file, health).
- #170, #175 (echo's admin token from the suite file; cortex 0.18).
- #158 (the wontfix on catching `PeerRefused`).
- smk762/argus-cortex#209, smk762/argus-cortex#212.
- `CLAUDE.md` "Facts the code doesn't show" (service URLs; reuse argus-cortex).
- README "Suite settings, service URLs and health".
- `src/argus_proof/evaluate.py` (`check_peer_urls`), `src/argus_proof/backends/echo.py` (`ECHO_PEERS`),
  `tests/conftest.py`.
- Related: [ADR-0014](0014-take-pose-from-argus-puppet-and-never-let-it-fail-a-run.md),
  [ADR-0015](0015-speak-through-argus-echo-with-per-run-clones-and-pinned-weights.md); cortex
  [ADR-0009](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0009-containers-read-a-root-owned-group-readable-suite-file.md)
  and [ADR-0010](https://github.com/smk762/argus-cortex/blob/dev/docs/adr/0010-name-service-variables-argus-service-and-declare-them.md);
  curator's sibling decision, [argus-curator ADR-0012](https://github.com/smk762/argus-curator/blob/dev/docs/adr/0012-find-servers-through-cortex-peer-urls.md).
