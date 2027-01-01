# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Security

- **Breaking:** every request, `GET` and `/health` included, is refused with `403` `untrusted Host` unless its `Host` is
  an IP address, `localhost`, `proof`, `argus-proof` or a name in `ARGUS_PROOF_TRUSTED_HOSTS`. A web page that pointed its
  own domain name at proof (DNS rebinding) could read its reports and their images. **Migration:** if a browser, proxy, probe
  or another service reaches proof by any other name (a machine name, `host.docker.internal`, a generated container
  name), add that name to `ARGUS_PROOF_TRUSTED_HOSTS`.

### Changed

- **argus-cortex 0.29.** The pin is `>=0.29.0,<0.30`.
- `failed_at`, and a speech manifest's `created_at`, are stamped to the second, not the microsecond.
- CI fails on dead files, exports and dependencies in `web/` (`npm run knip`, smk762/argus-ci#245).
- The demo's opsec check takes its rules from [argus-cortex's npm package](https://www.npmjs.com/package/@dragonhound/argus-cortex) instead of a copy here (smk762/argus-ci#245). Reserved example addresses such as `you@example.org` now pass.

### Removed

- **Breaking (library API):** `grid.plan_from_export` (use `build_grid(config, read_export_prompts(export_dir))`),
  `models.proof_major` (use `argus_cortex.schema_major`), `archive.ARCHIVE_VERSION`, which no archive ever recorded, and
  the `ENV_*` constants nothing read in `evaluate`, `reports`, `backends.echo` and `server.app` (use the setting's
  `.name` in `argus_proof.declared`).

### Fixed

- A caption or transcript holding U+2028, U+2029 or U+0085 no longer splits its JSON Lines row. The row was dropped from
  a grid's prompts and from the held-out check's training images, counted twice by `GET /exports`, and made a speech
  export unreadable.
- ImageReward's checkpoint is pinned by SHA256 in the scorer provenance, like every other scorer's weights.
- A stored report is fsynced before it replaces the old one, so a power cut can't leave it empty.

## [0.11.0] - 2026-12-26

### Security

- `minimatch` 11.0.26 in the demo's lockfile (GHSA-3924-r96c-gp9w; a lint-time dependency only).

### Added

- CI checks the branch rules (argus-ci's `branch-rules.yml`): only this repo's `dev` merges into `main`, and `main` is
  never ahead of `dev`.
- A nightly 45-minute Bombadil run on `dev`. The run on each pull request is now one minute instead of three.
- `CODEOWNERS` for the workflows, the agent instructions, `INVARIANTS.md` and the release checks.
- The hosted demo serves `robots.txt` and `sitemap.xml`; the sitemap lists each page's canonical link.

### Changed

- **The A1111 backend falls back to the suite-wide `ARGUS_A1111_URL`** when `A1111_BASE_URL` is unset, and a malformed
  URL is an error at startup, as for ComfyUI.
- The demo deploys from the `cloudflare-pages` environment, which holds the Cloudflare secrets.
- CI calls argus-ci v1.5.0 and runs the tests in four processes (`test-workers: 4`), so a PR waits less for them.
- CI passes on a fork's or Dependabot's pull request, which GitHub gives no secrets: it warns and checks the demo's
  export against the built-in opsec patterns only. An empty `OPSEC_DENYLIST` still fails every other run and the deploy.
- **Settings are declared and named `ARGUS_PROOF_*`** ([argus-cortex#409](https://github.com/smk762/argus-cortex/issues/409)).
  Every proof variable is declared in `argus_proof.declared` and read through `Setting.get()`, so the suite file
  works for all of them, and `.env.example` is generated from the declarations (CI checks it). The `PROOF_*` names
  (`PROOF_BACKEND`, `PROOF_MODELS_DIR`, `PROOF_WORKFLOW_TEMPLATE`, `PROOF_REMOTE_*`, `PROOF_LIKENESS_MODEL`,
  `PROOF_NUDENET_*`, `PROOF_PUPPET_*`, `PROOF_ECHO_*`, `PROOF_CORS_ORIGINS`, `PROOF_TRUSTED_HOSTS`) are now
  `ARGUS_PROOF_*`. **The old names still work** and log a deprecation once, and a peer URL still falls back to the
  suite-wide `ARGUS_<PEER>_URL`. `COMFYUI_BASE_URL`, `A1111_BASE_URL`, `ARGUS_GPU_*` and `PROOF_PORT` (compose) keep
  their names.
- **argus-cortex 0.23 and argus-ci v1.4.0.** The cortex pin is `>=0.23.0,<0.24`. File hashing, the atomic ingest write
  and the score clamp now use cortex's helpers; `argus_proof.hashing` re-exports `argus_cortex.hashing`.
- **The README compose snippet mounts the suite settings directory.** A compose file that runs proof now mounts
  `/etc/argus` read-only and joins gid 8120, matching the other services (argus-cortex#209). The old single-file
  bind of `~/.config/argus/suite.env` is gone: a non-root image cannot read a file that belongs to another user.
- **`.env.example` leaves `A1111_BASE_URL`, `PROOF_REMOTE_URL` and `PROOF_REMOTE_API_KEY` commented.** A copied
  file no longer pins the A1111 backend to localhost, and filling in only the remote key cannot send it to the
  placeholder host.
- Wire 1.20's `PoseComparison.close_excess` narrowing is labelled breaking on the wire version line, matching the
  0.9.0 notes: a reader built against 1.12–1.19 that accepted a negative value now treats a reply outside `[0, 1]`
  as "not checked".

### Fixed

- `argus-proof gate` refuses an empty run (0 images) whatever the thresholds, and an unsafe-rate ceiling fails on a
  report with no images instead of reading it as 0% unsafe.
- The leak check counts training faces with a degenerate embedding in `not_checked` instead of dropping them.
- Purging a run in the moment it finishes frees its `run_id` at once.
- A remote run that fails still restores every other image it had replaced when one restore fails, and reports the
  original error.
- Saving a HITL review or a refinement no longer blocks the server's other requests.
- `scripts/check_scorers.py` fails when `ldd` fails, instead of reporting every CUDA library as present.
- The demo's opsec check catches private IPv6 addresses ending in `::` and Windows home paths in any case of `Users`,
  and its CSP check refuses sources open to every host, such as `https://*` and `*:443`.
- Archive: restoring a pending image writes a temp file and `os.replace`s it into place, and an existing file is
  kept only when it already matches the zip member, so a truncated leftover is repaired.
- `/run/stream`: the run id is claimed on the event loop after the export reads, and released if the request is
  cancelled or `run_logs.open` fails before the worker starts.
- `GET /models` walks the model trees in the threadpool.
- Report lock files are joined under the reports root with `safe_join`.
- Archive: rewriting `passing_images.zip` refuses a member over 32 MiB instead of reading it whole, and a
  rewrite that fails no longer leaves its temp file behind.
- A packaged workflow template is loaded only by a single safe filename.
- The CUDA-library check in `scripts/check_scorers.py` (the `-score` image's smoke test) times out a hung `ldd`
  and fails, instead of waiting forever.

## [0.10.0] - 2026-12-18

### Security

- **Breaking, for operators: every write route needs `ARGUS_PROOF_API_TOKEN` on a server that isn't bound to
  loopback** ([ADR 0019](docs/adr/0019-require-a-service-token-for-write-routes-off-loopback.md), argus-cortex
  ADR-0012). Every route whose method isn't `GET`, `HEAD` or `OPTIONS` (`/run/stream`, `/score`, `PUT /report/{run_id}`,
  HITL, refine, the devmode `/purge` routes) takes `Authorization: Bearer <token>`: a missing or wrong token is a
  `401`, and with the variable unset those routes answer `503`. **The Docker image binds `0.0.0.0` inside the
  container, so a Docker deployment that takes writes must set it.** A `serve` bound to loopback with no token stays
  open; once set, the token is required there too, and `serve --host` off loopback warns when it is unset. Read-only
  mode and the cross-site guard still answer `403` first, so the public demo is unchanged. `/health` gains
  `api_token_required`. Reads, `GET /run/{run_id}/stream` re-attach included, need no token. Callers must send the token.
  **Prerequisite before setting `ARGUS_PROOF_API_TOKEN` (or deploying this image off loopback): argus-studio 0.7.0 or
  later** (its server adds the token to `/proof`'s writes, studio#361; older studios get `401`/`503`), **and no
  argus-mint in the deployment.** No argus-mint release sends proof a token yet (0.4.0 and `dev` send none), so its
  identity check (`POST /score`) and identity training (`POST /run/stream`) fail against this release off loopback; a
  deployment where argus-mint writes to proof stays on argus-proof 0.9.x, or keeps this release on loopback with the
  token unset, until an argus-mint release sends `ARGUS_PROOF_API_TOKEN`. A caller on plain
  `http://` to a host that isn't loopback sends it only when the host is in `ARGUS_PLAIN_HTTP_KEY_HOSTS`.
  `create_app` gains `open_without_token` (default `False`).

### Added

- **Bombadil** property-based UI testing for the hosted demo (#233): `web/bombadil/spec.ts` checks that exactly one seed is
  pressed, that the lightbox's title names the pressed seed, a prompt column and a grid row, that "Earlier" and "Later
  checkpoint" are disabled exactly on the first and last rows, that every tile shows one verdict glyph in its colour,
  that the lightbox image loads, and that every score chart is labelled, plus Bombadil's default no-error properties.
  CI's new `bombadil` job runs it for 3 minutes per push through argus-ci's reusable workflow, `continue-on-error`
  while it beds in. `@antithesishq/bombadil` 0.7.10 is a devDependency of `web/`.
- **Training-face leak check** (#122): does an output reproduce one real person from the training set? The new
  run-level `LeakScorer` embeds the training export's faces with InsightFace ArcFace (the identity stack, inside the
  scoring pass's GPU lease), groups them into identities, and matches each output face to its nearest training face.
  `EvalReport.leak` reports the worst output (`max_similarity`), the median, every output's match with its training
  image, identity and that identity's image count, and the training set's identity balance. It runs for any target
  category and by default wherever InsightFace is installed (`--scorers leak`, `"leak"` in `/run/stream`'s
  `scorers`). `argus-proof gate --max-leak` (`AcceptanceThresholds.max_leak`, off by default, not calibrated yet)
  fails a run whose worst output face is at or over the ceiling with the run-level code `face_leak`, and fails a run
  whose leak wasn't measured. `recommend --max-leak` routes a leak to curator (an over-represented person) or forge
  (overfit). Wire 1.21 (additive): `LeakReport`, `LeakMatch`, `LeakCluster`, `EvalReport.leak`,
  `AcceptanceThresholds.max_leak`, and `leak` in `RunScorerName`.
- `GET /run/{run_id}/stream` re-attaches to a `/run/stream` run: it replays the run's NDJSON frames from `start`,
  then follows live ones until the run ends, for any number of watchers at once. A finished run is replayed and the
  stream closes; a run this process isn't running and didn't end in the last 15 minutes is `404`, naming
  `/report/{run_id}`. The log per run keeps the first frame and the last 1000. `POST /run/stream` answers with an
  `X-Run-Id` header (exposed to CORS clients), and `/health` lists `run_reattach` in `capabilities`.
- Property-based tests (Hypothesis, a dev-only dependency) for the PNG metadata reader, the image gate, the verdict
  roll-up and review step, the archive's path check and the pass-rate statistics, and a model-based test of review,
  refinement and archive passes over a stored report. CI runs a fixed example set; `HYPOTHESIS_PROFILE=deep` hunts
  (#233).

### Changed

- A `/run/stream` run no longer depends on its client: it starts as soon as the request is accepted and runs to the
  end in its own thread, and a client that disconnects only stops watching. A client that left before the first
  frame used to keep the run from starting. A shutdown waits up to 300 s for runs still going, so they store their
  reports and give back their GPU leases before proof signs off the GPU broker; a run past that is cut off. A run
  whose client had disconnected was not waited for before.
- **Python 3.12 is the floor; 3.11 is dropped** (`requires-python = ">=3.12"`, was `>=3.11`; #238). The image builds
  `FROM python:3.13-slim` in both stages (was 3.11), CI tests 3.12 and 3.13 (was 3.11, 3.12 and 3.13), the release's
  install check runs on 3.12 and 3.13, the `score-imports` job resolves and imports the `[score]` extra on 3.13, and
  ruff targets `py312`. The `[score]` extra was checked on 3.13 with CPU torch; the CUDA `-score` image is first built on 3.13 at release.
- argus-cortex is pinned (`>=0.22.0,<0.23`; was `>=0.20,<0.21`). A set but unrecognised `ARGUS_PROOF_READ_ONLY` or
  `ARGUS_PROOF_DEVMODE` (`=enabled`) now stops the server at start, naming the variable, where it used to read as off.
- Package metadata: PyPI keywords and Trove `Topic ::` classifiers, so PyPI lists the package under its subject. They reach PyPI with the next release.

### Fixed

- The demo's evaluation grid rendered as one column on the live site: its column count was a `style="--cols:8"`
  attribute, which the page's CSP (`style-src 'self'`) blocks, and hydration doesn't re-apply a style that matches. It
  is now a class. The 404 page, Next's built-in one, was unstyled for the same reason and is now the site's own.
  `check-static` fails any style attribute or `<style>` block a page's own CSP blocks (#233).
- A stop (`SIGTERM`) no longer waits without limit while a `/run/stream` (or `GET /run/{run_id}/stream`) response
  is open, which let Docker's 10 s stop grace kill the server mid-run, before the shutdown's run drain (see Changed)
  could start. `argus-proof serve` now closes open responses after `--graceful-timeout` seconds (default 5,
  `ARGUS_PROOF_GRACEFUL_TIMEOUT`); the run goes on and the drain waits for it. Give the container a stop grace above
  both (`docker stop -t 330`, compose `stop_grace_period: 330s`; README "Stopping").
- `/run/stream` refuses (`409`) a client-supplied `run_id` that already has a stored report or a finished run dir,
  image and speech runs alike, instead of overwriting the report (and its HITL review and refinement) and mixing a new
  grid into the old run dir, or a run `GET /run/{run_id}/stream` can still re-attach to (unless it ended in
  `error`). A run whose generation failed may still be run again under its id.
- HTTP backends: a JSON reply that is not an object (a list, string, number or null) is now a `BackendError` naming
  the backend, not a `TypeError` later. `RemoteBackend` refuses `api_key` together with an injected `transport`
  (`ValueError`), where the key was silently dropped.
- Safety: a detector reading that is not a number is a broken reading (the image fails loud) instead of aborting
  the run; a NudeNet re-check that fails no longer hands over the earlier check's content rating; and a
  `PROOF_NUDENET_TIMEOUT` of `inf` or `1e400` falls back to the default instead of waiting forever.
- `score_files` (`POST /score`): filenames and crops of the wrong length are refused before the scoring pass, and each
  score is paired with its image by id, not by position.
- Release images: only the newest final `vX.Y.Z` moves `latest` and `latest-score`. A hotfix tag of an older line
  (v0.4.2 after v0.5.0) no longer repoints them backwards, through either the explicit `latest` tag or
  metadata-action's default `latest=auto`.
- Release: a re-run that rebuilt a file PyPI already holds with other bytes now fails before uploading, instead of
  being skipped as already published.
- Demo deploy: a push deploys only a `v*` tag, in the job's condition as well as its trigger.
- Demo deploy: a dispatch from a branch named `DEV` or a tag named `V1` no longer deploys. GitHub's `==` ignores
  case, so the job now checks the exact ref before any step has the deploy secrets.
- Archive: the check that a restored image lands inside its run directory now reads the path only once it is
  resolved until it stops changing, and a path that cannot be resolved, or that the OS cannot follow, is refused
  instead of raising. The answer is the same on Python 3.12 and 3.13, the versions this release supports (#233).
- Archive: a passing image whose id holds a dot and whose file has no suffix stays in `passing_images.zip` when the
  run is archived again. Its zip entry was read back as a shorter id and dropped as stale (#233).
- Gate: an infinite score on a weighted metric no longer auto-passes or auto-fails an image. Like a NaN, it sends
  the image to review (#233).
- Stats: `wilson_interval` always contains the observed proportion. Rounding could put the upper bound one float
  under 1.0 when every trial passed, and the lower bound one float over 0.0 when none did (#233).
- Release: the `-score` image's smoke test pipes `scripts/check_scorers.py` into the container on stdin. The image
  carries no source tree since 0.9.0, so `python scripts/check_scorers.py` found no file and `0.9.0-score` was not
  pushed; a `cortex-released` dispatch rebuilds it from the `v0.9.0` tag with this step.

## [0.9.0] - 2026-12-10

### Security

- `serve --cors` allows the localhost argus-studio frontend (`:3000`), not every origin. Name more origins with
  `--cors-origin` (repeatable) or `PROOF_CORS_ORIGINS`; `--cors-any` keeps the credential-less wildcard for a public
  read-only demo. A host that relied on `--cors` allowing any origin needs one of those now.
- A write (`POST`, `PUT`, `DELETE`, …) from a browser on an untrusted origin is a 403, whatever the CORS setting
  (argus-cortex `cross_site_refuse`, as curator does): CORS hides only the reply, and a form POST needs no
  preflight, so any page a user visited could start a GPU run. Trusted: no `Origin` (curl, the CLI, a server), a
  CORS origin `--cors` allows or names, and a page served from this same host when that host is an IP literal,
  `localhost` or listed in `PROOF_TRUSTED_HOSTS` (comma-separated DNS names). `--cors-any` opens reads only. A studio
  on another origin that writes to proof needs that origin named with `--cors-origin` / `PROOF_CORS_ORIGINS`.

### Added

- **Each scored image carries the suite's content rating** (wire 1.19, additive). The safety scorer already asks
  NudeNet about every image; it now also records argus-cortex's `rate_content` of that answer, `safe`, `suggestive`
  or `explicit`, the rubric curator rates by. `ImageScores.content_rating` and `ScoredImage.content_rating` (`POST
  /score`) hold it, and `AggregateScores.content_ratings` counts the rated images per rating. `explicit` is the reading
  that already makes `safety` unsafe; `suggestive` (a covered intimate class) is one the safety number never showed.
  **It is recorded only**: no gate, acceptance check or recommendation reads it, and no score changes. `null` when
  NudeNet did not rate the image.
- `RunManifest.proof_release` and `SpeechRunManifest.proof_release`: the argus-proof release that ran the run, beside
  the wire `proof_version`. `scripts/demo_tape.py` reports it, requires the runs to agree on it, and falls back to the
  installed release (saying so) only for manifests written before it. Wire `PROOF_VERSION` 1.17 (additive) (#164).
- Echo's admin token is read from the suite-wide `ARGUS_ECHO_ADMIN_TOKEN` (environment or suite file) when
  `PROOF_ECHO_ADMIN_TOKEN` is unset, so a host keeps one copy of echo's `ARGUS_ADMIN_TOKEN` (#170).
- The hosted demo has a `<link rel="canonical">`, so search engines stop treating URL variants as duplicates (#166).
- The hosted demo carries Open Graph and Twitter card tags (a 1200x630 `og.png`), so a link to it shows a preview card.
- The hosted demo deploys itself: `.github/workflows/pages.yml` publishes every `dev` commit that passes CI and checks the live site serves that build.
- **One suite-wide name per service URL** (argus-cortex 0.16 `peers`, argus-cortex#209). Each URL is read from
  proof's own variable, then the suite-wide one: `PROOF_NUDENET_URL` then `ARGUS_NUDENET_URL`, `PROOF_PUPPET_URL` then
  `ARGUS_PUPPET_URL`, `COMFYUI_BASE_URL` then `ARGUS_COMFYUI_URL` (then loopback), and `PROOF_ECHO_URL` then
  `ARGUS_XTTS_URL` for an XTTS-v2 run or `ARGUS_TTS_URL` for a Qwen3-TTS run. Proof's own variables still win, and
  `off` in one turns that service off for proof. With none set, nothing changes: no safety scorer, no pose block.
- **The suite settings file** (`argus_cortex.settings`): the CLI and server copy `~/.config/argus/suite.env` (or
  `/etc/argus/suite.env`) into the environment at startup for variables that are unset, so `HF_TOKEN`, the broker URL
  and token and the `ARGUS_<PEER>_URL` names can be set once per host.
- `GET /health` is argus-cortex's `ServiceHealth` (argus-cortex#212): it adds `service_version`, `started_at`, `wire`
  (`proof_version`), `checks`, `build` and `peer` (from `ARGUS_BUILD` and `ARGUS_PEER`). `status`, `service`,
  `version`, `read_only`, `devmode` and `capabilities` are unchanged. The README has the compose labels
  (`argus.peer: proof`) for a stack that runs proof.

### Changed

- CI calls argus-ci at its `v1.0.0` release, pinned by commit SHA, instead of the moving `@v1` tag; Dependabot proposes each later argus-ci release as a PR.
- **The Docker image runs as a non-root user** (`proof`, uid/gid 1000) instead of root. Its home is `/home/proof`
  (scorer weight caches under `/home/proof/.cache`). Mounted runs, reports and cache directories must be writable by uid
  1000: on an existing host, `sudo chown -R 1000:1000` the directories behind `ARGUS_PROOF_RUNS_DIR` and
  `ARGUS_PROOF_REPORTS_DIR` (argus-studio: `out/proof`).
- argus-cortex is pinned `>=0.20,<0.21` (was `>=0.16,<0.17`): 0.20's `pose_wire` is the contract proof reads puppet's
  comparison with (#217), 0.18's `argus_cortex.settings` reads echo's admin token from the suite file (#170), and
  0.16's `peers` and 0.15's broker selection below need it too. **Upgrading:** cortex 0.20 sends
  `ARGUS_GPU_BROKER_TOKEN` over plain `http://` only to loopback or a host listed in `ARGUS_PLAIN_HTTP_KEY_HOSTS`;
  otherwise the broker counts as unreachable and leases fall back to the host lock, so use https for argus-iris or
  list its host. Cortex 0.20 also moves the host GPU lock to `/run/argus-gpu` (its ADR-0014): change proof's lock
  mount along with every other GPU service's.
- **Puppet's `/compare` reply is validated with argus-cortex's `pose_wire.PoseSetComparison`**, the contract, not a
  local copy (#217). `PoseComparison.close_excess` is back in `[0, 1]` (wire 1.20), reverting 1.12's widening: puppet
  clamps it at 0 (`max(0, close_share - baseline_close_share)`, validated as a `Unit`) and has done so since it added
  the field (argus-puppet 3a8020c, before proof 0.6.0), so a negative value never arrived. The 0.6.0 entry that
  called a negative value "the healthy case" was wrong and now says so: a healthy run reads `0`. **Breaking, for consumers that built against wire 1.12 (proof
  0.6.0 to 0.9.0) and relied on a negative `close_excess`:** from wire 1.20 the field is never negative, and a reply
  outside `[0, 1]` leaves the comparison "not checked". No released proof version received a negative value from
  puppet, so the narrowing changes the contract, not any measured result. A reply outside the contract leaves the
  comparison "not checked", as any other refused puppet answer does, and a test now fails if proof's limits drift
  from cortex's.
- **A service URL that is set but malformed is an error, not a skipped scorer.** `PROOF_NUDENET_URL=ftp://...` used to
  leave the safety scorer off without a word, and a bad `PROOF_PUPPET_URL` left pose off with a warning. A value that
  is not an absolute `http(s)` URL now raises `PeerRefused`, naming the variable and never the value:
  `argus-proof serve` refuses to start, and a CLI run stops. An unset URL behaves as before.

- **`ARGUS_GPU_BROKER_URL` and `ARGUS_GPU_BROKER_TOKEN` are all the GPU broker needs** (argus-cortex 0.15,
  argus-cortex#204, argus-iris#47). The URL alone selects argus-iris; the tenant comes from `gpu-tenant.yaml`, which
  the image ships at `/app/gpu-tenant.yaml`, where cortex looks for it. `ARGUS_GPU_COORDINATOR` and
  `ARGUS_GPU_TENANT_MANIFEST` are gone from `.env.example` and the README, and `ARGUS_GPU_BROKER_FALLBACK` from
  `.env.example` (it still works). An explicit `ARGUS_GPU_COORDINATOR` still wins.
- **`argus-proof serve` registers with iris at startup** (`argus_cortex.gpu.aregistered` in its lifespan), keeps it
  registered and signs off at shutdown, so the broker knows proof's kinds before its first lease. It never holds up
  startup; a read-only server stays off the broker. The CLI still registers with its first lease.

### Fixed

- **The `-score` image scores identity on the GPU, and CLIP scoring no longer crashes the pass** (#109). Its
  `onnxruntime-gpu` is a CUDA 12 build beside torch's CUDA 13 libraries and couldn't load `libcurand.so.10`, so
  InsightFace silently ran on CPU; the image now installs `onnxruntime-gpu[cuda,cudnn]`, whose CUDA 12 libraries load
  beside torch's. And transformers 5 returns an output object from CLIP's `get_image_features`, which torchmetrics'
  `CLIPScore` calls `.norm` on: `clip_score` raised and took the whole scoring pass with it (0.8.0's `-score` image
  resolves transformers 5). Proof now computes CLIP score itself from `CLIPModel`'s `image_embeds` / `text_embeds` (the
  same `100·max(cos, 0)`; equal to `CLIPScore` to four decimals on transformers 4), and no longer depends on
  torchmetrics. `scripts/check_scorers.py`, the image build's smoke test, now fails on either: a library the CUDA
  provider links that no `nvidia-*` package provides (read with `ldd`, no GPU needed), and a `CLIPModel` that returns no
  `image_embeds` / `text_embeds` tensors. The `score` lease is 2500 MiB, the whole pass's measured 1872 MiB peak on an
  RTX 3090 rounded up (was 3500, partly estimated).

- Moderation: a detector that returns a non-mapping or a non-numeric score is recorded as that detector's failure,
  as an exception is, rather than aborting the whole pass (audit).
- `check-static` (hosted demo) finds a recording-container path (`/data/`, `/models/`, `/srv/`, `/mnt/`) in any
  quoting, mid-string and after `file://`, and scans the document an `<iframe srcdoc>` carries for foreign loads
  (audit).
- `gate`: a report with more passes than groups fails a `--min-pass-rate` check too, not only the Wilson-bound one;
  its `pass_rate` comes from the same mismatched counts.
- The remote backend removes the images and manifest it wrote on any failure, not only a `BackendError` (a progress
  sink that raises mid-run, say).
- The hosted demo's `check-static.mjs` resolves each URL as a browser does (tab/CR/LF dropped, `\` read as `/`,
  character references decoded) instead of matching a `//` prefix, and reads a repeated attribute as its first copy.
  It checks `src`, `href`/`xlink:href` (not on `<a>`), `srcset`/`imagesrcset`, `poster` and `background` on every tag
  (SVG `<image>`/`<use>`/`<feImage>`, `<input type=image>`, `<frame>`), `<meta http-equiv=refresh>` targets and
  standalone `.svg` files, and refuses any `<base>`.
- CI: every GitHub Action in `ci.yml`, `release.yml` and `pages.yml` is pinned to a commit SHA, and the demo deploys
  only for a push to this repository's own `dev`. A deploy in flight is never cancelled: deploys queue per environment
  (staging, production).
- Supply chain: Dependabot and uv wait 7 days before taking a new release (argus-cortex, the suite's own, exempt).
- Policy moderation: a detector that returns no verdict (`None`) counts as that detector failing on the item, never as
  safe (`{}` is the safe verdict); with no other detector covering it the item is a `ModerationError`. Each
  `ModerationReport` carries its own detector failures, and `PolicyModerator.failures` is gone: a moderator shared by
  the input and output sides, or by two runs, no longer holds one call's failures for the next to overwrite. Both
  Llama Guard prompts open the assistant turn (`add_generation_prompt=True`), where the model writes its verdict.
- The Docker image no longer carries the source tree, its `.git` history or the git binary: a build stage makes the
  wheel, and the runtime stage installs it and copies only `gpu-tenant.yaml` to `/app`.
- `gate --max-pose-cluster-share` (`AcceptanceThresholds.max_pose_cluster_share`) given without
  `--min-pose-diversity` turns the pose gate on instead of being silently ignored. The field is now optional (`None` =
  unset; the ceiling is still 0.75 when only the floor is set). Wire `PROOF_VERSION` 1.18 (additive)
  (audit pack-argus-proof-e91a3574c7).
- Tests that prove four earlier audit fixes fail without them, through behaviour rather than a missing name: a zTXt
  bomb past the default inflate cap, a live cross-origin redirect that must drop the bearer token, `explore` against a
  FiftyOne database that already holds the dataset, and a capped token grid measured by `tracemalloc` (10^6 combos
  instead of 10^9, so a regression can't exhaust CI's memory).
- Policy moderation (Llama Guard 3) holds a GPU lease when its model loads onto CUDA: `moderate-image` (the 11B Vision
  checkpoint) or `moderate-text` (the 8B one), one per pass, declared in `gpu-tenant.yaml` with estimated figures. The
  model is freed before the lease ends, and a refused lease is a `ModerationError` (#178).
- `explore --ingest`: Ctrl-C on the App wait ingests the tags as closing the App would, and any other error on the
  wait or during ingest keeps the dataset and prints the `--resume` retry line, so the App's tags aren't lost.
- Policy moderation keeps each call's detector failures to that call, so overlapping calls on one moderator can't drop
  or swap them, and an `unload()` from another thread mid-call can't leave a Llama Guard generation without its model.
- The demo's `check-static` refuses foreign loads from `<video>`, `<audio>`, `<object>`, `<embed>` and `<track>`
  (`poster` and `data` too), past a quoted `>` in a tag, and through CSS `url()`/`@import` in stylesheets, `<style>`
  blocks and `style` attributes. The opsec gate flags Windows home directories (`C:\Users\x`, `C:/Users/x`, WSL).
- The demo's `check-static` scans every text file of the export (JS chunks, RSC payloads, JSON, CSS), not only the
  pages and the tape; it catches a cross-origin load in any `srcset` candidate or with any quoting, and allows the
  site's canonical link in either attribute order. `csp.mjs` runs from a checkout path with a space and honours
  `NEXT_PUBLIC_BASE_PATH`. The opsec gate flags CGNAT/Tailscale addresses and all of `fe80::/10`. The score chart keeps
  at most five gridlines on a wide range.
- `explore`'s retry command after a failed ingest is shell-quoted and keeps `--rater`.
- A speech run asking for echo's stock weights loads them when `/health` doesn't say which checkpoint is selected,
  instead of speaking with whatever another run left selected, and a clip whose `X-Echo-Checkpoint` names another
  checkpoint than the requested one fails the run.
- `scripts/demo_tape.py` refuses runs recorded on another proof wire than the installed proof speaks: the tape names
  the installed release, which can't have run them.
- The demo's opsec gate (`web/scripts/opsec.mjs`) now refuses to run without its deny-list: `make pages` and the
  deploy fail unless `OPSEC_DENYLIST` is set. `OPSEC_NO_DENYLIST=1` skips it for a local build.
- `explore --ingest` no longer leaves the App's `rating:`/`reject:` tags unrecoverable when the ingest fails (a
  `ProofError`, or an unwritable path or full disk): the dataset is kept (made persistent) and the error prints the
  command that re-ingests it. The new `--resume` reopens an existing `--name` dataset with its tags instead of
  rebuilding it. The ingest report is written to a temp file and renamed, so a failed write no longer truncates the
  previous one.
- The `speak-qwen` lease asks for 5800 MiB (was 5200): Qwen3-TTS 0.6B with Base and CustomVoice loaded peaked at 5692 MiB
  speaking 27 s cloned utterances on an 8 GB RTX 4060 (5178 was a short utterance), and keeps that reserved while loaded.
- `score --require-scorers identity` (or `likeness`) exits 2 when the run's inputs leave that metric empty: no reference
  images, or for identity a `--target-category` other than `identity`. It used to pass.
- A speech run no longer loads echo's stock weights afterwards when `/health` did not report which checkpoint was
  selected before it: it logs `echo.checkpoint_not_restored` instead.
- The demo page labels a run that failed outright "failed", not "pending review", and `scripts/demo_tape.py` names a
  run whose manifest records no engine or `proof_version` instead of stopping on a `KeyError`.

## [0.8.0] - 2026-11-22

### Added

- A speech run's manifest records echo's `/health` `image.runtime` (`EchoImage.runtime`: python, torch, CUDA, cuDNN and
  the engine's libraries, from echo 0.3.0), so two runs can be compared on the stack that spoke them as well as on
  the release. Missing before echo 0.3.0 (`None`); a malformed entry is dropped rather than failing the run.
  Wire `PROOF_VERSION` 1.16 (additive).

### Fixed

- The `speak-qwen` lease asks for 5200 MiB (was 4800): Qwen3-TTS speaks clones only with its Base model loaded beside
  CustomVoice, measured at 5178 MiB peak on the 0.6B models (echo#6). Checked against a real argus-echo Qwen 0.3.0: a clone
  is spoken on `base`, the slot fingerprint recomputes, and the same seed gives byte-identical audio.

## [0.7.1] - 2026-11-22

### Fixed

- Speech runs work against a real argus-echo 0.2.0 engine. Two assumptions only the fake echo shared broke every run:
  echo's `/health` names its engines `xtts-v2` and `qwen-tts` (proof expected `xtts` / `qwen`), and a clone is spoken by
  the `voice_clone_id` `/clone-voice` answers with (`voice_clones/<id>/prompt.pt`), not by its bare `companion_id`.
  Checked against a real argus-echo XTTS 0.2.0: the weights fingerprint recomputes from `/health`, the same seed gives
  byte-identical audio, another seed differs, and the clone is deleted.

## [0.7.0] - 2026-11-22

### Added

- **Speech sample grids through argus-echo** (#118, part 1): `EchoBackend` and `EchoClient` (`backends/echo.py`)
  generate every prompt in every held-out reference voice at every seed on echo's XTTS-v2 or Qwen3-TTS engine
  (`PROOF_ECHO_URL`, `PROOF_ECHO_ADMIN_TOKEN`, `PROOF_ECHO_IMAGE`, `PROOF_ECHO_TIMEOUT`). One clone per reference per run,
  deleted afterwards; the run's checkpoint loaded and the previous one restored; each clip a float WAV pinned by
  SHA256; echo's weights fingerprint checked on every clip. GPU kinds `speak-xtts` and `speak-qwen`.
- Curator speech exports (#118, part 2, `speech.py`): `read_speech_export` reads `speech_manifest.jsonl` (1.x),
  `held_out_references` builds a run's reference voices from the held-out part, and `check_speakers_disjoint` refuses
  a reference whose corpus speaker label or speaker cluster is in the training export, or whose clip is a training
  clip by SHA256.
- `POST /run/stream` with `modality: speech` (#118, part 3): `SpeechRunRequest` names the training and held-out
  speech exports, the echo engine and checkpoint, the prompts and seeds. The references are checked against the
  training speakers before anything is generated (`400` on an overlap, `503` without `PROOF_ECHO_URL`), and the
  stream ends with a new `generated` frame. A body without `modality` is an image run, as before.
- Wire `PROOF_VERSION` 1.14 (additive): `SpeechRunSpec` / `SpeechReferenceSpec` in, `SpeechRunManifest` (`SpeechPrompt`,
  `SpeechReference`, `EchoImage`, `SpeechWeights`, `GeneratedClip`) out; then 1.15 (additive): `GeneratedFrame`.

### Changed

- argus-cortex `>=0.13,<0.14` (was `>=0.9,<0.10`), for the speech taxonomy (`TargetProfile.modality`,
  `SpeechCategory`) and `limits.open_audio` that speech evaluation (#118) builds on. Nothing proof uses changed.

## [0.6.0] - 2026-11-22

### Added

- **Every default scorer pins its loaded weights by SHA256** (#105): identity pins the ArcFace recogniser
  (`model_file`) and the face detector (the new `ScorerProvenance.extra_files`) and loads only those two models;
  CLIPScore pins its CLIP checkpoint's weights file; pyiqa pins every weights file it fetched or found cached
  (CLIP-IQA's RN50, CLIP-IQA+'s prompts). Pins are taken only after a load. Wire `PROOF_VERSION` 1.13 (additive).
- **Per-run scoring choices on `/run/stream`** (#110): `RunRequest.scorers` (a subset of `identity`, `likeness`,
  `clip_score`, `aesthetic`, `safety`, `pose`; phash dedup/diversity always run), `gate` (a `GateConfig` the run is
  judged and stored under), `target_category`, and `training_run_id` (forge's run, recorded in the `RunManifest`).
  `argus-proof score` gains `--scorers` and `--target-category`.

- **Run-level pose diversity and pose-copying evidence from argus-puppet** (#122, item 3): `PoseScorer` and
  `PuppetClient` (`scoring/scorers/pose.py`) post each output to argus-puppet's `/pose` over HTTP
  (`PROOF_PUPPET_URL`, `PROOF_PUPPET_TIMEOUT`; that host only, no redirects, a per-call deadline, `Retry-After`
  honoured on a busy 503, proof's priority as `X-Argus-Priority`) and fill the new top-level `EvalReport.pose` from
  `/stats`, plus `/compare` against the training frames when the export is readable here. Proof speaks puppet's wire
  (major 1, unknown fields ignored) and never depends on the package. Unset, it is reported unavailable (`GET
  /scorers`, the `score` warning, `--require-scorers pose`); down or erroring, the run still scores and the pose block
  says what wasn't measured (`None`, never `0.0`).
- `argus-proof gate --min-pose-diversity` / `--max-pose-cluster-share` (`AcceptanceThresholds.min_pose_diversity`,
  off by default; `max_pose_cluster_share` 0.75): an unmeasurable pose block fails it, a collapse fails with
  `pose_collapse`, and pose copying is only ever a `pose_copying` flag for review. Thresholds are calibrated on
  synthetic poses only. `GateCheck.code` carries those run-level codes.
- `recommend` routes a pose collapse to **curator** (narrow training poses, or outputs matching their mix) or the
  **grid** (`RecommendConfig.min_pose_diversity`, `argus-proof recommend --min-pose-diversity`; off by default).
- Wire `PROOF_VERSION` 1.10 (additive: `EvalReport.pose` and its models), then 1.11 (additive: the two pose
  thresholds and `GateCheck.code`), then 1.12 (breaking: widens `PoseComparison.close_excess` from `[0, 1]` to
  `[-1, 1]`, changing the accepted range of an existing field; reverted in 0.9.0, wire 1.20, because puppet
  never sends a negative value).

### Fixed

- A non-face subject (a scene, a helmeted or non-human character) no longer scores ArcFace `identity` 0.0 on every
  output: a run that declares its `target_category` leaves `identity` `None` (#106). An `identity` run with face
  references still scores an output with no face 0.0.
- `PoseComparison.close_excess` accepts a negative value, which no longer fails to parse. *Corrected in 0.9.0:* this
  entry was wrong. puppet has sent `max(0, close_share - baseline_close_share)` and validated it as a `Unit` since it
  added the field (argus-puppet 3a8020c, before this release), so a healthy run reads `0`, never a negative value, and
  this widening covered a value puppet doesn't send. 0.9.0 (wire 1.20) restores `[0, 1]`.
- Safety fails loud when a detector crashes or the NudeNet check fails (timeout, 5xx, unreadable image): the image
  reads NaN and is rejected by a `safety` hard gate, instead of `None` ("never ran"). A finite reading from another
  detector still wins.
- Re-archiving a run reconciles `passing_images.zip` with the current verdicts: an image rejected after it was
  zipped leaves the zip, and one sent back to pending is restored to the run directory.
- A HITL batch's own gate decides only that batch's images; the run's aggregate and verdict stay under the stored
  gate, so the stored verdict matches the stored gate.
- The A1111 backend always pins `sd_vae` (`"None"` without a VAE), so a run can't inherit an earlier run's VAE.
- Only a failed GPU lease acquisition reads as "GPU unavailable"; errors from the scoring work propagate as raised.
- ComfyUI asks each host its version once per run, so a host switch can't add a spurious `unknown`.
- The remote backend writes images only after the whole response validates: a failed run leaves no orphan files.
- Krippendorff's alpha ignores unpairable ratings: perfect agreement no longer reads `nan`, and a unit with one real
  rating no longer counts as scorable.
- InsightFace reports itself unavailable without `onnxruntime`.
- A pose pass that can't reach puppet no longer reports the previous pass's puppet models in provenance.
- Demo: the tape builder applies EXIF orientation, composites transparency onto white, checks seeds and scorers
  across runs, handles empty runs/reports/diversity, and swaps in a new tape only once it is fully built. The
  grid's column count follows the tape's prompt count, and the score chart handles empty and out-of-`[0, 1]` series.

## [0.5.2] - 2026-11-19

### Fixed

- **The `-score` image has `cv2` again**: 0.5.1's swap uninstalled `opencv-python`, which also deleted the `cv2/`
  directory that `opencv-python-headless` (already installed by another `[score]` dependency) shares, so `import
  pyiqa` failed with `No module named 'cv2'` and the image again wasn't published. The headless build is now
  reinstalled after the swap.

## [0.5.1] - 2026-11-19

### Fixed

- **The `-score` image imports `pyiqa`**: `pyiqa` pulls `opencv-python`, whose `cv2` needs `libxcb`, which
  `python:3.11-slim` doesn't ship, so the 0.5.0 score image failed its smoke test and wasn't published. The image now
  swaps in `opencv-python-headless` at the same version.

## [0.5.0] - 2026-11-19

### Added

- **A `likeness` metric for subjects ArcFace can't see** (#103): `LikenessScorer`, DINOv2 whole-image embedding
  cosine against the held-out reference set, for helmeted, chrome or non-human characters and for scenes. It runs on
  every target category when there are references, is in `default_scorers()` and `GET /scorers`, and the
  reference/training-set overlap refusal covers it. `PROOF_LIKENESS_MODEL` picks the checkpoint (default
  `facebook/dinov2-base`). `argus-proof gate --min-likeness` (`AcceptanceThresholds.min_likeness_mean`) floors its
  mean, like `--min-identity`; `RecommendConfig.min_likeness` routes a low one to forge (off by default, as the
  cosine isn't calibrated yet). `[score]` now declares `transformers>=4.38`, which it already pulled.
- `ScorerProvenance.model_file` pins the weights a scorer loaded by SHA256 (the likeness scorer's
  `model.safetensors`), the way a `RunManifest` pins the generation models. Wire `PROOF_VERSION` 1.8 (additive:
  `MetricScores.likeness`, `likeness` in `GateConfig`'s default weights at **0**, `min_likeness_mean`, `model_file`).
  The weight is 0 because the cosine is uncalibrated (its threshold comes from the mint pilot), so existing runs'
  composites don't change; likeness acts only through `--min-likeness`, a hard gate or an explicit weight.

- **`POST /score`** (argus-mint#51): score uploaded images (multipart `images`, 1-16) against an export's held-out
  `references/` with `likeness` and/or `identity`, an optional crop box per image (so a teaser's character is scored,
  not its background), and the target category. Returns a `ScoreResult` (per-image `MetricScores`, means, scorer
  provenance with pinned weights, the held-out check) and stores nothing. The held-out refusal applies (400), an
  unavailable scorer or a refused GPU lease is 503, read-only refuses it, and it runs under one interactive `score`
  lease. `/health` advertises `score`. Wire `PROOF_VERSION` 1.9 (additive: `ScoreRequest`, `CropBox`, `ScoredImage`,
  `ScoreResult`).
- **Scoring takes a GPU lease** (`score`, in-process, interactive, not preemptible, 3500 MiB, `model_mb` 0), declared
  in `gpu-tenant.yaml`. `score_images` holds it around the scoring pass when an available scorer runs on the GPU, so
  `argus-proof score` and `/run/stream` (which leases at `batch`, as part of a batch run) no longer use the GPU
  unannounced. The scorers free their models (`unload()`, `release_models`) before the lease ends, so proof still
  keeps nothing resident; each pass reloads them. The figure is the torch scorers' measured peak on an RTX 3090 plus
  an estimate for InsightFace on CUDA (see `gpu-tenant.yaml`). A refused lease is an `EvaluateError`.

- **Hosted demo** for proof.dragonhound.dev (`web/`): a static replay of one recorded evaluation. A synthetic-identity
  SDXL LoRA was trained for 1600 steps; proof scored each 320-step checkpoint and a no-LoRA baseline (8 prompts x 3
  seeds each) and the page shows where it peaks: score chart, the image grid with per-image scores and verdicts,
  proof's per-run reasons, the dataset and its pipeline. `scripts/demo_tape.py` builds the tape (metrics, verdicts,
  WebP images with no metadata, no host or container paths); `make pages` exports it with a hash CSP on every page.

- **A `-score` image** (`:<version>-score`, `:latest-score`) with the `[score]` stack, CUDA torch and onnxruntime-gpu
  (#99). The thin image scores phash only. The release smoke-tests every package-backed scorer in it before pushing.
- `argus-proof score` warns on stderr when a default scorer can't run here, so its metric will be empty.
  `--require-scorers identity,clip_score,…` exits 2 instead (#99).
- `argus-proof run --fail-fast`, to keep the old stop-at-the-first-failure behaviour (#100).
- The Dockerfile takes a `VERSION` build arg, so a context with no `.git` (a `git archive` export) builds (#99).
- CI's `score-imports` job installs the `[score]` extra and checks every package-backed scorer is available (#98).

### Changed

- **`argus-proof run` carries on past a failed run** (#100). The failed run's dir gets a `failed.json` (run_id,
  error) in place of a manifest, and any stale `manifest.json` from an earlier run of that id is removed. The command
  exits 1 at the end, listing each failed run. `score` on such a dir says it failed to generate. `/run/stream` writes
  the same marker.
- **ComfyUI retries a timed-out seed once** (#100). The stalled prompt is removed from the queue and interrupted,
  then resubmitted. `ComfyUIBackend(seed_retries=…)` sets the count. Only timeouts (the new `BackendTimeout`, a
  `BackendError`) retry.
- **`[score]` needs `pyiqa>=0.1.16`; ImageReward moved to its own `[preference]` extra** (#98). pyiqa 0.1.12 with
  timm 0.6 didn't import on numpy 2, so the aesthetic scorer silently dropped out. ImageReward pins
  `timm==0.6.13`, which pyiqa 0.1.16 can't use, so the two extras are declared conflicting.
- Run, image and export ids, and `--run-prefix`, are checked by argus-cortex's `fs.safe_name` instead of a local
  pattern (the same characters, whole string, at most 128 characters). argus-cortex is pinned `>=0.9,<0.10`
  (was `>=0.7,<0.8`).

### Fixed
- **Id and value checks match the whole string** (argus-cortex's `fullmatch` codemod,
  ai-code-auditor#56). With `re.match`, an anchored check like `^[A-Za-z0-9][A-Za-z0-9._-]*$`
  also accepted the value followed by a newline, because `$` matches before a final `\n`. The
  server's run and image ids, `--run-prefix`, the `$lora`/`$text_encoder` placeholders and the
  image-name match in `evaluate` now use `fullmatch`. The Llama Guard verdict parser and the
  literal-model-name refusal keep `match`.
- **Archiving a run again no longer loses its earlier passing images.** `archive_run` rewrote
  `passing_images.zip` from the images still on disk, but `blank_slate` had already deleted the ones
  zipped last time, so archiving after reviewing the pending images dropped them from both. It now
  appends to an existing zip and skips entries it already holds.

## [0.4.0] - 2026-11-16

Wire schema 1.6 (from 1.4): new fields and one changed default (payload shape unchanged, **breaking** for gate
and recommendation verdicts because the safety cutoff tightens from 0.5 to an exposed score of at least 0.2,
counting scores at or below the floor as unsafe).
Other changes an upgrade may notice: a template that names a model file literally is refused;
identity references that are copies of training images are refused; and argus-cortex moves to 0.7.

### Added
- **Identity references that are resized or re-encoded copies of training images are refused**
  (#87). With the `[score]` extra, the held-out check adds a whole-image pHash within 6 bits to
  the SHA256 match. Measured on real photos, a resize plus JPEG re-encode lands at 0–2 bits. A crop
  is still not caught. The report's `scorers` gains a `held-out-references` row naming the check
  that ran (`sha256+phash<=6`, `sha256` without the extra, or why none could).
- **GPU leases from the argus-iris broker** (#79). The `comfyui` and `diffusers` backends hold
  one `batch` lease per run (kinds `generate` on `comfyui` and `generate-local` in-process),
  through argus-cortex's coordinator and the host-wide `ARGUS_GPU_*` variables; unset, nothing
  is gated, as before. A ComfyUI run goes to the URL the grant names. Between seeds a run gives
  the lease back when `should_yield()` is set and queues again on the same node, since the
  manifest hashed that node's models. A refused or timed-out lease, or a broker error, fails the
  run with a message that says so, and a failed run is reported to the broker as failed.
  `gpu-tenant.yaml` declares both kinds; `.env.example` and the README list the variables.
- **The report names the NudeNet detector** (#80). The safety scorer asks the server
  (`NudeNetClient.info()`, cortex 0.7) and records `nudenet-640m`, `nudenet-320n`, or `nudenet`
  when the server doesn't say as its `model` in the report's `scorers`. Cross-run stats gain a
  `safety_detector` column, sliceable, so 320n and 640m safety figures aren't pooled.

- **Flux's text encoders and VAE are pinned by SHA256** (#77; wire 1.5). `RunSpec.text_encoders`
  and `RunManifest.text_encoders` (a `ModelRef` each) fill the Flux template's new
  `$text_encoder` / `$text_encoder_2` slots, and the template's VAE is `$vae`, so the manifest
  records the T5, CLIP-L and VAE a run loaded. A Flux run that names none gets
  `t5xxl_fp8_e4m3fn` + `clip_l` and `ae` (`workflow.model_defaults`), on `/run/stream`,
  `argus-proof run` and experiment cells. The slots and the list must match one for one.
  `/run/stream` takes `vae` and `text_encoders`; `argus-proof run` takes `--text-encoder`.
  `GridConfig` carries `vae` and `text_encoders`. The remote backend compares the field.

- **Identity references that are training images are refused** (#81). `evaluate.check_held_out`
  compares each reference's SHA256 with the export's training images (the export's files outside
  `references/`, plus the `manifest.jsonl` rows' `exported_path`/`abs_path`). `/run/stream`
  answers `400` before generating, and `argus-proof score` exits 1 when the run's `source_manifest`
  is readable. Exact copies only; near-duplicates are #87.
- CLAUDE.md has a "Must never happen" table naming the check behind each rule (#81). New guards:
  no in-process AGPL import, no heavy optional dependency at module load, no committed model weights
  and none fetched by the Dockerfile, a wire change bumps `PROOF_VERSION` (a schema digest per
  version in `test_schema.py`), and every test the table cites exists.

### Fixed
- `argus-proof run --vae` reaches the run. It was accepted and dropped.

### Changed
- **Breaking, for gate and recommendation verdicts — the safety cutoff is set for NudeNet 640m** (#84; wire 1.6): an exposed score of at least
  0.2 is unsafe. `AcceptanceThresholds.unsafe_safety_floor` and `RecommendConfig.unsafe_safety_floor`
  default to 0.8 (were 0.5), as does `safety_tail_aggregate(unsafe_below=)`, and an image **at or
  below** the floor counts as unsafe (was strictly below), so an exposed score of exactly 0.2 is
  caught. 0.2 is NudeNet's reporting floor, so any exposed detection now counts, as in curator and
  cull. Conservative by design; it may flag the odd false positive. `safety.EXPOSED_UNSAFE_AT`,
  `UNSAFE_SAFETY_FLOOR` and `is_unsafe()` are the single definition.
- **A template that loads a model file by name is refused** (#77). A loader input such as
  `vae_name`, `clip_name1`, `unet_name` or `ckpt_name` must be a placeholder, since a literal file
  would load without a SHA256 in the manifest. A user template with a hard-coded file needs a slot.
- The `diffusers` and `a1111` backends refuse `text_encoders`, as they refuse `guidance`.
- **The suggested NudeNet server is the suite's shared 640m** (#80): argus-retina's
  `ghcr.io/smk762/argus-retina-nudenet` (run as a shared server), in `.env.example`, the README and the
  safety scorer's docstring, in place of the upstream 320n image.
- **argus-cortex `>=0.7,<0.8`**, with the `[remote,yaml]` extras for the broker client and
  tenant-manifest loading (was `>=0.4,<0.5`).

## [0.3.0] - 2026-11-15

### Added
- **A new argus-cortex rebuilds the published image.** `release.yml` also runs on
  the `cortex-released` dispatch argus-cortex's release sends: only the image job runs,
  rebuilding the newest final `v*` tag without cache and republishing its tags, so the
  image picks up the cortex its pyproject range now resolves to.
- **`GET /report/{run_id}/manifest`** (#57) serves the `RunManifest` behind a
  report (checkpoint, VAE, LoRAs, sampling, prompt, seeds), so studio can prefill
  `/darkroom` from a passed run (argus-studio#125). It is `404` when there is no report,
  `410 Gone` when the report was kept but its run dir was pruned, and `400` for an
  unreadable manifest or one belonging to another run. `GET /health` gains a
  `capabilities` list (`["report_manifest"]`) so a client can detect the route.
- **Wire schema 1.4** (#58): `ReportSummary` and the `/run/stream` frames join
  `schema/proof-wire.schema.json`. New `ScoringFrame` and `CompleteFrame` models, plus the
  `RunStreamFrame` union discriminated by `type`, describe every NDJSON line, and the server
  builds its frames from them. `ReportSummary` moved to `argus_proof.models` and is still
  importable from `argus_proof.reports`.
- **Flux LoRAs** (#60): `SamplingParams.guidance` (wire 1.4; same field as darkroom's)
  and a `$guidance` template slot. A packaged `comfyui_flux_lora.json` is picked when
  the base checkpoint sits under `checkpoints/flux/`, with SDXL's template for every
  other family, unless `PROOF_WORKFLOW_TEMPLATE` overrides both. `/run/stream` and
  `argus-proof run` take `guidance`, and leaving out `cfg`/`sampler`/`scheduler`/`guidance`
  gets the family's defaults (Flux: cfg 1, `euler`/`simple`, guidance 3.5).
- **Devmode purge** (#59): `POST /purge/{run_id}` deletes one run's report and run dir,
  and `POST /purge` deletes all of them. They're registered only with `ARGUS_PROOF_DEVMODE=1`
  (`serve --devmode`) and need a `{"confirm": "purge"}` body. A run still generating gets
  `409`, and read-only mode refuses them. The HITL review and refinement go with the report.
  `/health` gains `devmode`, and lists `purge` in `capabilities` when the routes work.
  `/run/stream` now also refuses (`409`) a `run_id` that is already generating.
- **Llama Guard 3 moderation adapters** (#67): `LlamaGuardImageDetector`
  (Llama-Guard-3-11B-Vision) and `LlamaGuardTextDetector` (Llama-Guard-3-8B) now run
  the model instead of raising `NotImplementedError`. They lazy-load, place the model
  through cortex's `resolve_device`, and score each flagged category with P(unsafe) at
  the verdict token. `parse_guard_output` reads the verdict. The checkpoints are gated
  (`HF_TOKEN`); the README covers the licenses. `[moderation]` now needs
  `transformers>=4.45`.

### Changed
- **The wire schema lists defaulted fields as required where proof always sends them**
  (#58), like curator's `RESPONSE_ONLY`: the `EvalReport` tree, `RunManifest`, `ReportSummary`,
  the stream frames, `GateResult`, `RejectArchive` and the grid plan. Models a client
  builds (`RunSpec`, the configs, `SamplingParams`, `RejectReason`, `ProgressEvent`) are
  unchanged. The payloads proof sends and the Python models' validation are the same. A consumer that validates
  against `schema/proof-wire.schema.json` (or uses generated client types) now rejects one of these payloads that
  omits such a field; proof never sends one. This shipped as part of wire 1.4, marked additive for that reason.

### Fixed
- **A run is refused instead of silently dropping a value** (#60) when the template
  has no slot for it: a non-empty negative prompt (`$negative`, which Flux templates
  don't have), `guidance` (`$guidance`), or `clip_skip` above 2 (`$clip_skip`). The
  `diffusers` and `a1111` backends refuse `guidance`. ComfyUI renders validate before
  the first seed is queued.
- **`clip_skip` 1 no longer selects CLIP's last layer** (#60, as darkroom #19): ComfyUI
  gets `-max(clip_skip, 2)`, so 1 and 2 both mean the penultimate layer SDXL uses.
  `-1` blanked some SDXL checkpoints. A rerun of an older `clip_skip: 1` manifest
  now renders at layer -2.
- **Moderation no longer reads as safe when a Guard model can't load** (#67).
  `PolicyModerator` re-raises `ModerationError` (a gated checkpoint with no token, an
  unreadable verdict) instead of skipping the detector as flaky. Other per-item errors
  are still skipped.
- README drift (#65): the policy-moderation section lists the `sexual` category;
  the route list adds `/health`, `/scorers` and `/report/{run_id}/image_at/{index}`;
  the CLI section documents `argus-proof schema [--check]`; the `gate` example is
  copy-pasteable and mentions `--confidence`; the experiment sample cell id is
  corrected; the diffusers limitations and the ImageReward-less default scorer set
  are noted.

## [0.2.2] - 2026-10-26

### Added
- `CHANGELOG.md`, with sections for every published version (#52).
- `release.yml` creates a **GitHub Release** for each `v*` tag once the version is on PyPI (#52).
  Release notes come from that version's section in this file, and a missing section fails the job.
  The built wheel and sdist are attached. Re-running the job updates the existing Release instead
  of failing. Tags containing `-`, `rc`, `a<n>` or `b<n>` become pre-releases.

### Security
- The Docker image no longer trusts **emSign ECC Root CA - G3** after the eMudhra/emSign
  certificate incident
  ([details](https://discuss.python.org/t/information-for-python-users-regarding-emudhra-emsign-ca-certificate-security-incident/109576)).
  uv is pinned to 0.13.5 instead of `:latest`, because a cached `:latest` can still be a
  pre-0.13.4 digest. The system CA bundle, which urllib callers such as the ComfyUI backend use,
  disables emSign ECC Root CA - G3 and the Comodo AAA cross-sign root. The image installs pip 26.2.2
  (hash-pinned) and `certifi>=2026.10.19`.
- `certifi>=2026.10.19` is pinned in the `dev` extra.

## [0.2.1] - 2026-07-22

### Fixed
- Release workflow: a TestPyPI failure no longer blocks the real PyPI publish. `publish-pypi` still
  runs after the TestPyPI rehearsal but only requires the build and install-test jobs, and a
  TestPyPI failure still fails the run. Before this, v0.1.0 and v0.2.0 shipped container images
  with no wheel on PyPI.
- `httpx2` added to the `dev` extra. Starlette's `TestClient` prefers it and raises when neither
  `httpx2` nor `httpx` is installed.

## [0.2.0] - 2026-07-21

### Added
- **Replay / read-only mode** (#45). `ARGUS_PROOF_READ_ONLY=1` (or `serve --read-only`) serves
  stored reports but refuses live GPU evaluation and other writes with 403.
  `/health` reports `read_only`. Off by default.
- `GET /scorers` lists the scorers and whether each one is available.
  `GET /report/{run_id}/image_at/{index}` serves a run's image by position, a seed-free URL for
  blind review.
- **Policy-taxonomy moderation** (#41). `argus_proof.moderation` scores images and input prompts
  against a category taxonomy (sexual, violence, hate, self-harm, weapons, shocking, illegal) with
  per-category tail stats. A Llama Guard adapter is available behind the new `[moderation]` extra.
- `RejectReason.category` attributes a HITL reject to a policy category. This bumps
  `PROOF_VERSION` to 1.3 (additive).
- Cross-run stats can slice by `step_config` and by experiment labels (`label:<key>`) (#36).

### Changed
- `GridConfig` and `ExperimentMatrix` share a common `GridAxes` base instead of duplicating its
  fields (#37).
- The server uses the shared `argus_cortex.server` write guard (#47) instead of a local
  `BaseHTTPMiddleware`, which buffered the `/run/stream` NDJSON stream. Requires
  `argus-cortex>=0.2.0`.

### Security
- `image_at` validates the image id it gets from a stored report, which closes a path traversal
  that allowed arbitrary image reads. A 404 no longer echoes the image id.

## [0.1.0] - 2026-07-17

First release: the MVP evaluation pipeline for trained LoRAs.

### Added
- Versioned wire contract (`PROOF_VERSION` 1.2) with a generated JSON Schema
  (`schema/proof-wire.schema.json`).
- Generation backends behind one protocol: ComfyUI, in-process diffusers, AUTOMATIC1111, and a
  remote endpoint that speaks the proof wire. Every run records a model manifest with hashes.
- Prompt-grid builder that reads curator export captions.
- Scoring spine (composite gate with auto-pass, auto-fail and HITL bands, plus near-duplicate
  collapse) and the scorers: phash dedup and diversity, ArcFace identity against a held-out
  reference set, CLIPScore / pyiqa / ImageReward quality, and NudeNet safety.
- HITL review and an optional refinement re-rank of the passing subset.
- Reject archival.
- CI acceptance gate with Wilson intervals (`argus-proof gate`, exit 0/1/2).
- Cross-run stats store (parquet) with pooled pass-rate intervals per slice and Krippendorff's alpha.
- Routed recommendations (`argus-proof recommend`).
- A/B experiment matrix with a GPU-hour budget guardrail and optional Optuna search.
- FiftyOne exploration (`argus-proof explore`) behind the `[fiftyone]` extra.
- CLI verbs `run`, `score`, `report`, `inspect`, plus a FastAPI server (`argus-proof serve`) with
  `/run/stream`, report/HITL/refine endpoints, and model and export listings.
- Container image `ghcr.io/smk762/argus-proof`.

[Unreleased]: https://github.com/smk762/argus-proof/compare/v0.11.0...HEAD
[0.11.0]: https://github.com/smk762/argus-proof/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/smk762/argus-proof/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/smk762/argus-proof/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/smk762/argus-proof/compare/v0.7.1...v0.8.0
[0.7.1]: https://github.com/smk762/argus-proof/compare/v0.7.0...v0.7.1
[0.7.0]: https://github.com/smk762/argus-proof/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/smk762/argus-proof/compare/v0.5.2...v0.6.0
[0.5.2]: https://github.com/smk762/argus-proof/compare/v0.5.1...v0.5.2
[0.5.1]: https://github.com/smk762/argus-proof/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/smk762/argus-proof/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/smk762/argus-proof/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/smk762/argus-proof/compare/v0.2.2...v0.3.0
[0.2.2]: https://github.com/smk762/argus-proof/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/smk762/argus-proof/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/smk762/argus-proof/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/smk762/argus-proof/releases/tag/v0.1.0
