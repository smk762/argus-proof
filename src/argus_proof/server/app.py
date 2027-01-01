"""FastAPI micro-server for argus-proof (peer to argus-forge on :8104).

Routes:

    GET  /health                          -> ServiceHealth (status, service, version, read_only, capabilities, ...) + devmode
    GET  /exports                         -> {exports: [...]}  (curator export dirs to evaluate against)
    GET  /models                          -> {checkpoints: [...], loras: [...]}  (engine-loadable names)
    GET  /scorers                         -> {scorers: [{metric, name, available}]}  (installed-scorer probe)
    POST /run/stream                      -> NDJSON: generate a seed-set, score it, store the report
    GET  /run/{run_id}/stream             -> NDJSON: re-attach to a run (its frames so far, then live ones)
    POST /score                           -> ScoreResult (multipart images scored vs an export's references; not stored)
    GET  /reports                         -> {reports: [ReportSummary, ...]}  (run browser)
    GET  /report/{run_id}                 -> EvalReport
    PUT  /report/{run_id}                 -> EvalReport   (store/overwrite a scored report)
    GET  /report/{run_id}/manifest        -> RunManifest  (the validated setup; 410 if the run dir is gone)
    GET  /report/{run_id}/refined         -> {images: [...]}  (passing subset, refined order first)
    GET  /report/{run_id}/image/{image_id} -> image bytes (from the run dir; ids, never paths)
    GET  /report/{run_id}/image_at/{index} -> image bytes (by report position; seed-free blind-review URL)
    POST /report/{run_id}/hitl            -> EvalReport   (apply a HITL review, recompute)
    POST /report/{run_id}/refine          -> EvalReport   (second-pass re-rank of the passing subset)
    POST /purge/{run_id}                  -> {run_id, report, run_dir}  (devmode only: delete one run)
    POST /purge                           -> {reports, run_dirs}        (devmode only: delete every run)

Reports are served from a directory of ``<run_id>.json`` files
(``$ARGUS_PROOF_REPORTS_DIR``, default ``reports/``); generated runs live under
``$ARGUS_PROOF_RUNS_DIR`` (default ``runs/``). Images are addressed by
``(run_id, image_id)`` — both validated against a strict charset — so no
client-supplied filesystem path is ever resolved (no traversal surface).

Every route that isn't a read (``GET``/``HEAD``/``OPTIONS``) needs ``$ARGUS_PROOF_API_TOKEN`` as a bearer token
(argus-cortex ``server.api_token``, cortex ADR-0012, docs/adr/0019): a missing or wrong one is ``401``. With it unset
those routes answer ``503`` unless ``create_app(open_without_token=True)``, which ``serve`` passes only for a loopback
bind; once set it is required on loopback too.

A run started by ``POST /run/stream`` runs in its own thread and outlives the request: a client that disconnects
stops watching, not the run. ``GET /run/{run_id}/stream`` re-attaches, replaying the run's frames from the first
(see :mod:`argus_proof.server.runlog`), and works for any number of watchers at once.

Set ``$ARGUS_PROOF_READ_ONLY`` (or ``create_app(read_only=True)``) for
replay/demo mode (issue #45): stored reports keep serving, but every mutating
request — live GPU eval (``POST /run/stream``) above all — is refused with
``403``, so the GPU-less public demo host can't kick off compute. ``GET /health``
echoes the resolved flag so the frontend can hide the "run evaluation" action.

Set ``$ARGUS_PROOF_DEVMODE`` (or ``create_app(devmode=True)``) to register the
``/purge`` routes, which delete a run's report *and* its run dir (issue #59).
Reports are the evaluation record, so the routes don't exist otherwise; they
need a ``{"confirm": "purge"}`` body, refuse a run that is still generating
(``409``), and read-only mode refuses them like every other write.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import secrets
import shutil
import tempfile
import threading
import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Annotated, Any, Literal

import structlog

try:
    from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
    from fastapi.concurrency import run_in_threadpool
    from fastapi.responses import FileResponse, StreamingResponse
except ImportError as exc:  # pragma: no cover
    raise ImportError("Server requires: pip install argus-proof[server]") from exc

from argus_cortex.fs import PathRefused, safe_join, safe_name
from argus_cortex.gpu import aregistered
from argus_cortex.server import (
    HostGuard,
    WriteGuard,
    api_token,
    api_token_required,
    constant_refuse,
    cross_site_refuse,
    env_flag,
)
from argus_cortex.service import install_health
from argus_cortex.taxonomy import TargetCategory
from pydantic import BaseModel, Discriminator, Field, Tag, ValidationInfo, field_validator, model_validator

from argus_proof import __version__, gpu
from argus_proof.declared import (
    API_TOKEN,
    CORS_ORIGINS,
    DEVMODE,
    EXPORTS_DIR,
    READ_ONLY,
    TRUSTED_HOSTS,
)
from argus_proof.models import (
    MAX_SCORE_IMAGES,
    MAX_SPEECH_PROMPTS,
    PROOF_VERSION,
    CheckpointName,
    CompleteFrame,
    EchoEngine,
    EvalReport,
    GateConfig,
    GeneratedFrame,
    LoRASpec,
    ProgressEvent,
    ProofError,
    RunManifest,
    RunScorerName,
    RunSpec,
    SamplingParams,
    ScoreRequest,
    ScoreResult,
    ScoringFrame,
    SpeechRunSpec,
    validate_checkpoint_name,
)
from argus_proof.refinement import RefinementRequest, refined_ranking
from argus_proof.reports import HitlRequest, ReportStore, ReportSummary, summarise_report
from argus_proof.server.runlog import RunLogs

logger = structlog.get_logger()

# Ceilings on one /run/stream request: every seed is a generation of width x
# height for `steps` iterations, and the endpoint is reachable from the demo
# host, so an unbounded body could queue thousands of images or one OOM render.
MAX_RUN_SEEDS = 64
MAX_RUN_STEPS = 200
MAX_RUN_SIDE = 2048
# Ceiling on one uploaded image for POST /score (bytes); sides are held to MAX_RUN_SIDE.
MAX_SCORE_BYTES = 32 * 1024 * 1024

# Where the run trigger reads curator exports from (compose mounts /data/out here).
ENV_EXPORTS_DIR = EXPORTS_DIR.name

# Replay/demo mode (issue #45): serve stored reports but refuse every mutating
# request — live GPU eval above all — so the GPU-less public demo host can't
# kick off compute. Truthy values: 1/true/yes/on.
ENV_READ_ONLY = READ_ONLY.name

# Dev mode (issue #59): registers the /purge routes that delete runs. Off by
# default — reports are the evaluation record. Compose sets it from DEVMODE.
ENV_DEVMODE = DEVMODE.name

# The service token every route that isn't a read needs (cortex ADR-0012, docs/adr/0019): ARGUS_PROOF_API_TOKEN, so
# one suite-file line can reach proof and its callers. argus-studio and argus-mint don't send it yet.
API_TOKEN_ENV = API_TOKEN.name

# CORS origins to allow besides the localhost studio frontend, comma-separated (lens, curator and forge spell theirs
# <PEER>_CORS_ORIGINS too).
ENV_CORS_ORIGINS = CORS_ORIGINS.name
# DNS names this server is reached by whose same-host browser writes are trusted, comma-separated (curator's
# CURATOR_TRUSTED_HOSTS). An IP literal or localhost needs no entry.
ENV_TRUSTED_HOSTS = TRUSTED_HOSTS.name
# Browser origins a bare --cors allows: the argus-studio dev frontend.
_LOCALHOST_ORIGINS = ["http://localhost:3000", "http://127.0.0.1:3000"]

# How long shutdown waits for /run/stream runs still going (a client that left doesn't hold the request open, so
# nothing else would), in seconds. Runs past it are cut off: a hung engine can't hold the process open forever.
RUN_DRAIN_TIMEOUT_S = 300.0

# The body a /purge request must carry (same as argus-darkroom's).
_PURGE_CONFIRM = {"confirm": "purge"}

# Claimed in the active-run set while ``POST /purge`` runs, so no run starts
# mid-purge without holding the lock (and blocking the event loop) throughout.
# Not a valid run id (fails _is_safe_id), so it can't collide with one.
_PURGING_ALL = "*purge-all*"


# run_id / image_id / export names become path segments under a fixed root: argus-cortex's
# safe_name allows one segment (starts alphanumeric, then letters, digits, '.', '_' or '-'),
# matched against the whole string, so traversal is impossible by construction.
def _is_safe_id(value: str) -> bool:
    try:
        safe_name(value)
    except PathRefused:
        return False
    return True


_IMAGE_MEDIA = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}

_MODEL_SUFFIXES = (".safetensors", ".ckpt", ".pt")


def _require_safe(value: str, label: str) -> str:
    if not _is_safe_id(value or ""):
        raise HTTPException(status_code=400, detail=f"invalid {label} {value!r}")
    return value


# What ``GET /health`` reports as ``service``: the package name, and the ``argus.service`` compose label.
SERVICE_NAME = "argus-proof"

# Optional routes a client can't infer from ``version`` alone, advertised on
# ``GET /health`` so a consumer (argus-studio) can tell an older proof that
# lacks a route from a run that lacks the data. Append-only.
CAPABILITIES = ("report_manifest", "run_reattach")
# Advertised on top of CAPABILITIES only when devmode registers /purge.
DEVMODE_CAPABILITIES = ("purge",)
# Advertised on top of CAPABILITIES only when the host isn't read-only (which refuses POST /score).
WRITE_CAPABILITIES = ("score",)

# The response header that names the run a /run/stream response follows, so a client knows the id to re-attach to
# (GET /run/{run_id}/stream) before the run's first frame arrives.
RUN_ID_HEADER = "X-Run-Id"

# The message a refused write carries in read-only mode.
_READ_ONLY_REFUSAL = "argus-proof is in read-only (replay) mode; writes and live evaluation are disabled"


class RunRequest(BaseModel):
    """One evaluation request: generate a control seed-set for a LoRA, score it, store the report.

    The prompt comes from ``prompt`` when given, otherwise from the named
    curator ``export``'s captions (first base prompt). ``export`` is a
    directory *name* under ``$ARGUS_PROOF_EXPORTS_DIR``, never a path. When the
    export contains a ``references/`` subdir its images drive identity scoring
    (held out — they must not overlap the training set).

    ``cfg`` / ``sampler`` / ``scheduler`` / ``guidance`` left out take the
    checkpoint family's defaults (``workflow.sampling_defaults``): SDXL's
    cfg 7 / dpmpp_2m / karras, or Flux's cfg 1 / euler / simple / guidance 3.5.
    ``vae`` / ``text_encoders`` left out take its model defaults
    (``workflow.model_defaults``): none for SDXL, Flux's ``ae`` VAE and T5 +
    CLIP-L encoders. An explicit ``null`` VAE or ``[]`` keeps them off.

    Scoring: ``scorers`` narrows the pass to those metrics (all of them when
    left out; phash dedup and diversity always run), ``gate`` replaces the
    default :class:`GateConfig` (e.g. to weight or hard-gate ``likeness``, which
    has weight 0 by default), and ``target_category`` is the run's target
    profile: ArcFace ``identity`` scores only an ``identity`` run. ``training_run_id``
    links the report to the training run that produced the LoRA (argus-forge's
    ``RunEvent.run_id``) and is recorded in the run's manifest.
    """

    modality: Literal["image"] = "image"
    lora: str
    base_checkpoint: str
    lora_weight: float = 1.0
    export: str | None = None
    prompt: str | None = None
    negative_prompt: str = ""
    seeds: list[int] = Field(default_factory=lambda: [1, 2, 3], min_length=1, max_length=MAX_RUN_SEEDS)
    steps: int = Field(default=25, gt=0, le=MAX_RUN_STEPS)
    cfg: float | None = None
    sampler: str | None = None
    scheduler: str | None = None
    guidance: float | None = Field(default=None, ge=0)
    width: int = Field(default=1024, gt=0, le=MAX_RUN_SIDE)
    height: int = Field(default=1024, gt=0, le=MAX_RUN_SIDE)
    clip_skip: int = 1
    vae: str | None = None
    text_encoders: list[str] | None = None
    run_id: str | None = None
    training_run_id: str | None = Field(default=None, min_length=1, max_length=200)
    scorers: list[RunScorerName] | None = Field(default=None, min_length=1)
    gate: GateConfig | None = None
    target_category: TargetCategory = "identity"

    @field_validator("scorers")
    @classmethod
    def _unique_scorers(cls, v: list[str] | None) -> list[str] | None:
        if v is not None and len(set(v)) != len(v):
            raise ValueError(f"scorers repeats a name: {v}")
        return v

    @model_validator(mode="after")
    def _family_defaults(self) -> RunRequest:
        from argus_proof.backends.workflow import model_defaults, sampling_defaults

        for key, value in model_defaults(self.base_checkpoint).items():
            if key not in self.model_fields_set:
                setattr(self, key, value)
        if self.text_encoders is None:  # an explicit null is no encoders
            self.text_encoders = []

        for key, value in sampling_defaults(self.base_checkpoint).items():
            # guidance is only defaulted when the client sent nothing at all for
            # it: an explicit null keeps it off (e.g. a custom Flux template).
            if getattr(self, key) is None and (key != "guidance" or key not in self.model_fields_set):
                setattr(self, key, value)
        return self


class SpeechRunRequest(BaseModel):
    """A speech evaluation request (``modality: speech``, #118): every prompt in every held-out voice at every seed.

    ``export`` is the curator speech export the voice trained on and ``references`` the held-out one (two exports:
    curator writes one split part each), both directory *names* under ``$ARGUS_PROOF_EXPORTS_DIR``. A reference
    whose speaker is in ``export`` is refused before anything is generated. ``checkpoint`` is the fine-tune echo
    loads from its checkpoint root (``null``: the stock weights, a baseline). ``language`` defaults to the
    references' shared language label. The run is generated by the argus-echo engine at ``$ARGUS_PROOF_ECHO_URL``,
    which must be ``engine``.
    """

    modality: Literal["speech"]
    engine: EchoEngine
    checkpoint: CheckpointName | None = None
    export: str
    references: str
    prompts: list[str] = Field(min_length=1, max_length=MAX_SPEECH_PROMPTS)
    language: str | None = Field(default=None, min_length=2, max_length=16)
    seeds: list[int] = Field(default_factory=lambda: [1, 2, 3], min_length=1, max_length=MAX_RUN_SEEDS)
    run_id: str | None = None
    training_run_id: str | None = Field(default=None, min_length=1, max_length=200)

    @field_validator("checkpoint")
    @classmethod
    def _valid_checkpoint(cls, v: str | None) -> str | None:
        return None if v is None else validate_checkpoint_name(v)

    @field_validator("export", "references")
    @classmethod
    def _safe_export_name(cls, v: str, info: ValidationInfo) -> str:
        try:
            return safe_name(v, label=info.field_name or "export")
        except PathRefused as exc:
            raise ValueError(str(exc)) from exc


def _modality(body: Any) -> str:
    """Which request model a ``/run/stream`` body is: ``modality``, defaulting to ``image`` (every client before #118)."""
    value = body.get("modality", "image") if isinstance(body, dict) else getattr(body, "modality", "image")
    return value if value in ("image", "speech") else "image"


# The /run/stream body: an image run (the default) or a speech run, by ``modality``.
RunBody = Annotated[
    Annotated[RunRequest, Tag("image")] | Annotated[SpeechRunRequest, Tag("speech")], Discriminator(_modality)
]


# The names the suite's own containers reach proof by: its ``argus.peer`` name and its compose service name. No public
# DNS record can hold a single-label name, so a rebound page can't carry one. Trusted for the Host check only: a page
# served from one of them still can't write unless ARGUS_PROOF_TRUSTED_HOSTS lists it.
OWN_HOSTS = ("proof", "argus-proof")


def create_app(
    cors: bool = False,
    cors_origins: list[str] | None = None,
    reports_dir: str | None = None,
    runs_dir: str | None = None,
    exports_dir: str | None = None,
    read_only: bool | None = None,
    devmode: bool | None = None,
    cors_allow_any: bool = False,
    trusted_hosts: list[str] | None = None,
    open_without_token: bool = False,
) -> FastAPI:
    """Create the proof FastAPI application.

    CORS: *cors* allows the localhost argus-studio frontend, *cors_origins* names more origins (omitted, it falls
    back to ``$ARGUS_PROOF_CORS_ORIGINS``, comma-separated), and *cors_allow_any* (or a literal ``"*"`` among the origins)
    lets any origin read, without credentials. Naming an origin or allowing any turns CORS on.

    Writes from a browser are gated on ``Origin`` whatever the CORS setting (argus-cortex ``cross_site_refuse``):
    none (curl, the CLI, a server) or a named / localhost CORS origin passes, and so does a page served from this
    same host when that host is an IP literal, ``localhost`` or in *trusted_hosts* (omitted, ``$ARGUS_PROOF_TRUSTED_HOSTS``).
    Any other origin's write is a 403, ``--cors-any`` included: it opens reads only.

    Every request, reads included and in read-only mode too, is a 403 ``untrusted Host`` unless its ``Host`` is an IP
    literal, ``localhost``, ``proof``, ``argus-proof`` or in *trusted_hosts* (DNS rebinding, ADR 0021).

    ``reports_dir`` / ``runs_dir`` / ``exports_dir`` override where reports,
    generated runs, and curator exports live; omitted they fall back to
    ``$ARGUS_PROOF_REPORTS_DIR`` / ``$ARGUS_PROOF_RUNS_DIR`` /
    ``$ARGUS_PROOF_EXPORTS_DIR``.

    ``read_only`` enables replay/demo mode (issue #45): stored reports are still
    served, but every mutating request — live GPU eval (``POST /run/stream``)
    above all — is refused with ``403`` so the GPU-less demo host can't kick off
    compute. Omitted (``None``) it falls back to ``$ARGUS_PROOF_READ_ONLY``;
    ``GET /health`` reports the resolved flag.

    ``devmode`` registers the ``/purge`` routes (issue #59); omitted it falls
    back to ``$ARGUS_PROOF_DEVMODE``. ``GET /health`` reports it, and lists
    ``purge`` in ``capabilities`` when the routes will actually work (devmode
    on and not read-only).

    Every route that isn't a read needs ``$ARGUS_PROOF_API_TOKEN`` as a bearer token. With it unset they answer
    ``503`` unless *open_without_token*, which ``serve`` passes only for a loopback bind; an embedder is closed by
    default. ``GET /health`` reports ``api_token_required``. The write guards above answer first, so read-only and
    cross-site refusals stay ``403``.
    """
    from argus_proof.backends.base import MANIFEST_NAME, BackendError, clear_failed, mark_failed
    from argus_proof.evaluate import EvaluateError, check_peer_urls, load_manifest, runs_root

    # A malformed service URL (ARGUS_PROOF_NUDENET_URL, ARGUS_PUPPET_URL, ...) stops the server here, naming the variable:
    # found only at the first run, a typo would read as "that scorer is not configured".
    check_peer_urls()
    read_only = env_flag(READ_ONLY) if read_only is None else read_only
    devmode = env_flag(DEVMODE) if devmode is None else devmode

    # The worker threads of /run/stream runs still going; shutdown waits for them (see _drain_runs).
    run_threads: set[threading.Thread] = set()

    def _drain_runs(timeout: float) -> None:
        """Wait up to *timeout* seconds in all for the runs still going to end and store their reports."""
        deadline = time.monotonic() + timeout
        for thread in list(run_threads):
            thread.join(max(0.0, deadline - time.monotonic()))
        left = sorted(thread.name for thread in list(run_threads) if thread.is_alive())
        if left:
            logger.warning("shutdown.runs_cut_off", runs=left, timeout_s=timeout)

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        # With ARGUS_GPU_BROKER_URL set, proof is argus-iris's tenant from startup, not from its first lease, and
        # signs off at shutdown. Never blocks or fails startup; a no-op for the local coordinators. A read-only server
        # spends no GPU, so it stays off the broker.
        if read_only:
            yield
            return
        async with aregistered(gpu.default_coordinator()):
            try:
                yield
            finally:
                # Runs whose clients left hold no request open, so the server would stop under them: let them finish
                # (and give back their GPU leases) before signing off the broker.
                await asyncio.to_thread(_drain_runs, RUN_DRAIN_TIMEOUT_S)

    app = FastAPI(
        title="Argus Proof",
        description="Post-training LoRA evaluation: generated samples in, scored verdicts out.",
        version=__version__,
        lifespan=lifespan,
        # One app-wide dependency, so a route added later is covered without being named. No route is exempt: proof
        # has no /admin route with a token of its own.
        dependencies=[Depends(api_token(API_TOKEN_ENV, open_without_token=open_without_token))],
    )

    if read_only:
        # Read-only means NO mutation at all: a public demo must not let visitors
        # overwrite the shared report tape (PUT / HITL / refine) or spend GPU (run).
        # constant_refuse gates every unsafe method, so it covers every write route
        # — current and future — without per-route guards to forget. The shared
        # WriteGuard is pure ASGI (not BaseHTTPMiddleware), so it never wraps or
        # buffers the NDJSON stream POST /run/stream returns. Registered before CORS
        # so that, when CORS is enabled, CORSMiddleware stays outermost and a
        # cross-origin 403 still carries its CORS headers.
        app.add_middleware(WriteGuard, refuse=constant_refuse(_READ_ONLY_REFUSAL))

    raw_origins = cors_origins if cors_origins is not None else (CORS_ORIGINS.get() or "").split(",")
    origins = list(dict.fromkeys(o.strip().rstrip("/") for o in raw_origins if o.strip()))
    wildcard = cors_allow_any or "*" in origins
    cors_on = cors or bool(origins) or wildcard
    named = list(dict.fromkeys([*_LOCALHOST_ORIGINS, *(o for o in origins if o != "*")]))

    if trusted_hosts is None:
        trusted_hosts = [h.strip() for h in (TRUSTED_HOSTS.get() or "").split(",") if h.strip()]
    if not read_only:
        # CORS is not a write boundary: a form POST is CORS-safelisted, so a browser sends it with no preflight and
        # any page the user visits can drive POST /run/stream (GPU time) or a devmode /purge; the same-origin policy
        # only hides the reply. So every unsafe method is gated on Origin. The origins CORS names are trusted (none
        # under a bare wildcard: --cors-any opens reads only); a page this host serves is trusted when the host is an
        # IP literal, localhost or a ARGUS_PROOF_TRUSTED_HOSTS name. Registered before CORS, which stays outermost so a
        # refused write still carries its CORS headers.
        trusted_origins = named if cors_on else []
        app.add_middleware(WriteGuard, refuse=cross_site_refuse(trusted_origins, trusted_hosts))
    # Read-only mode too: a page on a DNS name rebound to this machine could otherwise read every report and image.
    app.add_middleware(HostGuard, trusted_hosts=(*trusted_hosts, *OWN_HOSTS))

    if cors_on:
        from fastapi.middleware.cors import CORSMiddleware

        # A bare --cors allows the localhost studio frontend, not every origin (audit pack-argus-proof-58a4a18931):
        # any site a user visits must not be able to read proof's API from their browser. Any origin is an explicit
        # opt-in (--cors-any, a public read-only demo), and never with credentials: with a wildcard Starlette
        # reflects any Origin, so every site could drive the mutating routes (a devmode /purge included).
        app.add_middleware(
            CORSMiddleware,
            # nosemgrep: python.fastapi.security.wildcard-cors.wildcard-cors - only on the --cors-any opt-in, credential-less
            allow_origins=["*"] if wildcard else named,
            allow_credentials=not wildcard,
            allow_methods=["*"],
            allow_headers=["*"],
            expose_headers=[RUN_ID_HEADER],
        )

    store = ReportStore(reports_dir)

    # run_ids a live /run/stream is generating into (or a purge is deleting),
    # so a purge can't pull a run dir out from under its generation and two
    # streams can't write into the same run dir.
    active_runs: set[str] = set()
    active_lock = threading.Lock()
    # Each run's frames, so a client can re-attach to it (GET /run/{run_id}/stream).
    run_logs = RunLogs()
    app.state.run_logs = run_logs

    def _claim_run(run_id: str) -> None:
        with active_lock:
            if run_id in active_runs or _PURGING_ALL in active_runs:
                raise HTTPException(status_code=409, detail=f"run {run_id!r} is in progress")
            active_runs.add(run_id)

    def _release_run(run_id: str) -> None:
        with active_lock:
            active_runs.discard(run_id)

    def _claim_new_run(run_id: str, run_dir: Path) -> None:
        """Claim *run_id* for a new run: ``409`` if it is generating, or if it already holds a stored report or a
        finished generation (a ``manifest.json`` in its run dir), which a new run would overwrite and mix into. A
        run whose generation failed (its manifest replaced by ``failed.json``) may be run again under the same id.

        A run still re-attachable by ``GET /run/{run_id}/stream`` is refused too unless it ended in ``error`` or
        published nothing (its thread never started): a new run would replace that log under its watchers. Holding
        the claim means the earlier worker has released it, so its last frame is final even if it hasn't closed the
        log yet (it releases just before closing): a client retrying as soon as it reads ``error`` isn't refused."""
        _claim_run(run_id)
        try:
            log = run_logs.get(run_id)
            last = log.last if log is not None else None
            reattachable = last is not None and last.get("type") != "error"
            taken = reattachable or store.has(run_id) or (run_dir / MANIFEST_NAME).is_file()
        except BaseException:
            _release_run(run_id)  # an unreadable reports or runs dir must not hold the id until a restart
            raise
        if taken:
            _release_run(run_id)
            raise HTTPException(
                status_code=409,
                detail=f"run {run_id!r} already exists: choose another run_id (or, in devmode, purge it first)",
            )

    def _runs_root() -> Path:
        return runs_root(runs_dir)

    def _serve_run_image(run_id: str, image_id: str) -> FileResponse:
        """Serve <runs_root>/<run_id>/<image_id>.<ext> (ids only, never paths).

        Both ids are validated here — not just at the route — so every caller,
        including ones that resolve ``image_id`` from a stored report (``image_at``),
        is held to the strict filename charset and can't join a traversal path under
        the runs root.
        """
        _require_safe(image_id, "image_id")
        run_dir = _runs_root() / safe_name(run_id, label="run_id")
        for suffix, media_type in _IMAGE_MEDIA.items():
            path = run_dir / f"{image_id}{suffix}"
            if path.is_file():
                return FileResponse(path, media_type=media_type)
        # Don't echo image_id: for the by-index (blind-review) route it is
        # ``<run_id>-<seed>``, and leaking the seed defeats that URL's purpose.
        raise HTTPException(status_code=404, detail=f"no such image in run {run_id!r}")

    def _load_report(run_id: str) -> EvalReport:
        """Load one stored report, mapping storage errors to HTTP consistently:
        missing -> 404; unreadable/invalid (``ProofError`` or a pydantic
        ``ValidationError``, a ``ValueError``) -> 400 rather than a bare 500."""
        try:
            return store.get(run_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"no report for run {run_id!r}") from exc
        except (ProofError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    def _exports_root() -> Path | None:
        value = exports_dir or EXPORTS_DIR.get()
        return Path(value) if value else None

    def _resolve_export(name: str) -> Path:
        """The export dir called *name* under the exports root — names, not paths."""
        _require_safe(name, "export name")
        root = _exports_root()
        if root is None:
            raise HTTPException(status_code=503, detail=f"no exports directory configured — set {ENV_EXPORTS_DIR}")
        try:
            path = safe_join(root, name, label="export name")
        except PathRefused as exc:
            raise HTTPException(status_code=400, detail=f"invalid export name {name!r}") from exc
        if not path.is_dir():
            raise HTTPException(status_code=404, detail=f"no export named {name!r}")
        return path

    # GET /health: argus-cortex's ServiceHealth (the suite's one health body), with proof's own ``devmode`` beside
    # it. ``read_only`` tells the UI whether live evaluation is available: a replay/demo host reports ``True`` and
    # the frontend hides the "run evaluation" action (argus-studio#59). ``capabilities`` lists optional routes (see
    # CAPABILITIES); ``purge`` appears only when devmode is on and the host isn't read-only. Proof has no loading
    # phase and probes no dependency here, so ``status`` is always ``ok`` and ``checks`` is empty.
    install_health(
        app,
        service=SERVICE_NAME,
        version=__version__,
        wire={"proof_version": PROOF_VERSION},
        capabilities=[
            *CAPABILITIES,
            *([] if read_only else WRITE_CAPABILITIES),
            *(DEVMODE_CAPABILITIES if devmode and not read_only else []),
        ],
        read_only=read_only,
        extra=lambda: {
            "devmode": devmode,
            "api_token_required": api_token_required(API_TOKEN_ENV, open_without_token),
        },
    )

    @app.get("/exports")
    def list_exports() -> dict[str, list[dict]]:
        """Curator export dirs (containing manifest.jsonl) available to evaluate against.

        Sync ``def`` so FastAPI runs the manifest reads in a threadpool, off the event loop.
        """
        root = _exports_root()
        if root is None or not root.is_dir():
            return {"exports": []}
        exports: list[dict] = []
        # nosemgrep: handler-scans-all - exports are few and the answer is the whole list; counting rows re-reads each manifest, so cache it if exports grow
        for child in sorted(root.iterdir()):
            manifest = child / "manifest.jsonl"
            if not child.is_dir() or not manifest.is_file() or not _is_safe_id(child.name):
                continue
            try:
                n_rows = sum(1 for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip())
            except (OSError, UnicodeDecodeError):
                continue
            exports.append(
                {
                    "name": child.name,
                    "n_rows": n_rows,
                    "has_references": (child / "references").is_dir(),
                }
            )
        return {"exports": exports}

    @app.get("/models")
    def list_models() -> dict[str, list[str]]:
        """Checkpoints + LoRAs under $ARGUS_PROOF_MODELS_DIR, named as the engine loads them
        (relative to each root's checkpoints/ / loras/ subdir — the ComfyUI layout;
        ARGUS_PROOF_MODELS_DIR may list several roots separated by os.pathsep). Walking those
        trees is filesystem work, so this is a sync ``def`` and FastAPI runs it in the
        threadpool, as ``list_exports`` and ``list_scorers`` already do."""
        from argus_proof.evaluate import models_roots

        result: dict[str, set[str]] = {"checkpoints": set(), "loras": set()}
        for root in models_roots():
            for key in result:
                base = root / key
                if not base.is_dir():
                    continue
                result[key].update(
                    str(p.relative_to(base))
                    # nosemgrep: handler-scans-all - operator-managed model dirs, small; the answer is the whole listing
                    for p in base.rglob("*")
                    if p.is_file() and p.suffix.lower() in _MODEL_SUFFIXES
                )
        return {key: sorted(names) for key, names in result.items()}

    @app.get("/scorers")
    def list_scorers() -> dict[str, list[dict]]:
        """Which scorers a run applies and whether this image can run each, so the
        UI can warn up-front when the learned metrics aren't installed (a run then
        falls back to all-HITL). The set mirrors ``evaluate.score_images`` exactly
        (via :func:`all_reporting_scorers`). Probing ``available`` *imports* each
        scorer's extra (no model weights load, but a real import), so this is a
        sync ``def`` — FastAPI runs it in a threadpool, keeping those imports off
        the event loop."""
        from argus_proof.evaluate import all_reporting_scorers

        rows: list[dict] = []
        for scorer in all_reporting_scorers():
            prov = scorer.provenance()  # carries the metric for every scorer (incl. phash dedup/diversity)
            rows.append({"metric": prov.metric, "name": prov.name, "available": scorer.is_available()})
        return {"scorers": rows}

    async def _ndjson(frames: AsyncIterator[dict]) -> AsyncIterator[str]:
        async for frame in frames:
            yield json.dumps(frame) + "\n"

    def _watch(run_id: str, frames: AsyncIterator[dict]) -> StreamingResponse:
        return StreamingResponse(_ndjson(frames), media_type="application/x-ndjson", headers={RUN_ID_HEADER: run_id})

    def _stream_run(run_id: str, body: Callable[[Callable[[dict], None], Callable], None]) -> StreamingResponse:
        """Start *body* in a worker thread and stream the frames it emits as NDJSON, ending with an ``error`` frame
        if it raises. *body* gets ``emit(frame)`` and ``on_progress(event)`` (a backend's progress sink). The run
        must already be claimed (:func:`_claim_run`); the worker releases it.

        The frames go to the run's log and this response is only its first watcher: a client that disconnects stops
        watching, and the run goes on to store its report. ``GET /run/{run_id}/stream`` re-attaches.
        """
        from argus_proof.evaluate import EvaluateError

        try:
            log = run_logs.open(run_id)
        except BaseException:
            _release_run(run_id)  # the caller claimed the id; a refused open must not hold it until restart
            raise

        def error_frame(message: str) -> dict:
            return ProgressEvent(run_id=run_id, type="error", message=message).model_dump(exclude_none=True)

        def work() -> None:
            errored = False  # the backend already streamed an error frame

            def on_progress(event) -> None:  # noqa: ANN001 - ProgressEvent
                nonlocal errored
                errored = errored or event.type == "error"
                log.publish(event.model_dump(exclude_none=True))

            try:
                body(log.publish, on_progress)
            except (EvaluateError, ProofError, ValueError) as exc:
                if not errored:
                    log.publish(error_frame(str(exc)))
            except Exception as exc:  # noqa: BLE001 - CUDA OOM, OSError, a dropped engine: still end with a frame
                # Without this the stream stops with neither `complete` nor `error`.
                logger.exception("run_stream.failed", run_id=run_id)
                if not errored:
                    log.publish(error_frame(f"{type(exc).__name__}: {exc}"))
            finally:
                _release_run(run_id)  # before the log ends: a client that saw the end can purge
                log.close()
                run_threads.discard(threading.current_thread())

        # A thread of its own rather than the request's executor: the run must not depend on the request, its loop
        # or its client. Daemon, so a hung engine can't hold the process open at shutdown past the lifespan's drain.
        thread = threading.Thread(target=work, name=f"proof-run-{run_id}", daemon=True)
        run_threads.add(thread)
        try:
            thread.start()
        except BaseException:
            run_threads.discard(thread)
            _release_run(run_id)
            log.close()
            raise
        return _watch(run_id, log.follow())

    def _image_inputs(request: RunRequest) -> tuple[RunSpec, Path, list[Path]]:
        """Resolve the export. The handler claims the run after this returns.

        File I/O, so ``run_stream`` calls this in a threadpool and only then claims the id and opens the stream.
        """
        from argus_proof.evaluate import EvaluateError, check_held_out, reference_images
        from argus_proof.grid import read_export_prompts

        # Resolve everything that can fail on bad input BEFORE streaming starts,
        # so the client gets a clean 4xx instead of an error frame mid-stream.
        references: list[Path] = []
        source_manifest: str | None = None
        prompt = request.prompt
        if request.export is not None:
            export_dir = _resolve_export(request.export)
            source_manifest = str(export_dir / "manifest.jsonl")
            refs_dir = export_dir / "references"
            if refs_dir.is_dir():
                references = reference_images(refs_dir)
                try:
                    check_held_out(references, export_dir)  # before any GPU spend
                except EvaluateError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
            if prompt is None:
                prompts = read_export_prompts(export_dir)
                if not prompts:
                    raise HTTPException(
                        status_code=400,
                        detail=f"export {request.export!r} has no captions/.txt sidecars — supply a prompt",
                    )
                prompt = prompts[0]
        if prompt is None:
            raise HTTPException(status_code=400, detail="supply a prompt or an export to source one from")

        run_id = request.run_id or f"proof-{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}"
        _require_safe(run_id, "run_id")

        spec = RunSpec(
            run_id=run_id,
            base_checkpoint=request.base_checkpoint,
            vae=request.vae,
            text_encoders=list(request.text_encoders or []),
            loras=[LoRASpec(name=request.lora, weight=request.lora_weight)],
            sampling=SamplingParams(
                sampler=request.sampler,
                scheduler=request.scheduler,
                steps=request.steps,
                cfg=request.cfg,
                guidance=request.guidance,
                clip_skip=request.clip_skip,
                width=request.width,
                height=request.height,
            ),
            prompt=prompt,
            negative_prompt=request.negative_prompt,
            seeds=request.seeds,
            source_manifest=source_manifest,
            training_run_id=request.training_run_id,
        )
        run_dir = _runs_root() / run_id
        return spec, run_dir, references

    @app.post("/run/stream")
    async def run_stream(request: RunBody) -> StreamingResponse:
        """Generate + score + store one evaluation run, streaming NDJSON progress.

        Frames: ``start`` (total images) / ``image`` (one landed) / ``progress``
        / ``scoring`` / ``complete`` (the stored report's summary) / ``error``,
        each a ``RunStreamFrame`` member, built from those models so the stream
        can't drift from the wire schema. Generation runs in a worker thread of
        its own and outlives this request: a client that disconnects only stops
        watching, and ``GET /run/{run_id}/stream`` (the ``X-Run-Id`` header names
        the id) re-attaches. A ``modality: speech`` body
        (:class:`SpeechRunRequest`) generates a speech grid instead and ends with
        a ``generated`` frame (#118).
        """
        if isinstance(request, SpeechRunRequest):
            spec, run_dir, client, speaker_check = await run_in_threadpool(_speech_inputs, request)
            # Claim on the loop, after the export reads: a cancel during those reads then holds no id, and a
            # cancel or a refused log open before the worker starts still releases it.
            _claim_new_run(spec.run_id, run_dir)
            try:
                return _open_speech((spec, run_dir, client, speaker_check))
            except BaseException:
                _release_run(spec.run_id)
                raise

        from argus_proof.evaluate import backend_from_env, score_images

        # Export reads happen in a worker: this handler stays on the loop only to open the stream.
        spec, run_dir, references = await run_in_threadpool(_image_inputs, request)

        run_id = spec.run_id
        _claim_new_run(run_id, run_dir)

        def body(emit: Callable[[dict], None], on_progress: Callable) -> None:
            backend = backend_from_env()
            try:
                result = backend.generate(spec, run_dir, progress=on_progress)
            except BackendError as exc:
                with contextlib.suppress(OSError):  # the error frame is what the client sees
                    mark_failed(run_dir, run_id, str(exc))
                raise
            with contextlib.suppress(OSError):  # a stale marker from an earlier failed run of this run_id
                clear_failed(run_dir)
            emit(ScoringFrame(run_id=run_id, n_images=len(result.images)).model_dump(mode="json"))
            # Scoring is part of this batch run, so its lease is batch too.
            report = score_images(
                result.manifest,
                result.images,
                references=references,
                gate=request.gate,
                scorers=request.scorers,
                target_category=request.target_category,
                priority="batch",
            )
            store.save(report)
            emit(CompleteFrame(run_id=run_id, report=summarise_report(report)).model_dump(mode="json"))

        try:
            return _stream_run(run_id, body)
        except BaseException:
            _release_run(run_id)
            raise

    def _speech_inputs(request: SpeechRunRequest) -> tuple[SpeechRunSpec, Path, Any, Any]:
        """Read the speech exports. The handler claims the run after this returns.

        File I/O, so ``run_stream`` calls this in a threadpool. The handler then claims the id and ``_open_speech``
        starts the stream on the loop.
        """
        from argus_proof.backends.echo import EchoClient, EchoError
        from argus_proof.speech import (
            SpeakerOverlap,
            SpeechExportError,
            check_speakers_disjoint,
            held_out_references,
            read_speech_export,
        )

        training_dir = _resolve_export(request.export)
        references_dir = _resolve_export(request.references)
        try:
            training = read_speech_export(training_dir)
            held_out = read_speech_export(references_dir)
            references = held_out_references(held_out)
            speaker_check = check_speakers_disjoint(references, training)
        except SpeakerOverlap as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except SpeechExportError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        language = request.language
        if language is None:
            found = {r.language for r in references}
            if len(found) != 1 or None in found:
                raise HTTPException(
                    status_code=400, detail="the references don't share one language label: supply `language`"
                )
            language = found.pop()
        try:
            client = EchoClient.from_env(engine=request.engine, priority="batch")
        except EchoError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        run_id = request.run_id or f"proof-speech-{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}"
        _require_safe(run_id, "run_id")
        try:
            spec = SpeechRunSpec(
                run_id=run_id,
                engine=request.engine,
                checkpoint=request.checkpoint,
                language=language,
                prompts=request.prompts,
                references=references,
                seeds=request.seeds,
                source_manifest=str(training.manifest),
                references_manifest=str(held_out.manifest),
                training_run_id=request.training_run_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        run_dir = _runs_root() / run_id
        return spec, run_dir, client, speaker_check

    def _open_speech(prepared: tuple[SpeechRunSpec, Path, Any, Any]) -> StreamingResponse:
        """``/run/stream`` for a speech run (#118): generate through argus-echo and end ``generated``.

        The export reads already happened in ``_speech_inputs``, so a bad export is a clean 4xx/503 and no GPU work
        starts.
        """
        from argus_proof.backends.echo import EchoBackend

        spec, run_dir, client, speaker_check = prepared

        def body(emit: Callable[[dict], None], on_progress: Callable) -> None:
            result = EchoBackend(client, priority="batch").generate(spec, run_dir, progress=on_progress)
            m = result.manifest
            emit(
                GeneratedFrame(
                    run_id=spec.run_id,
                    n_clips=len(m.clips),
                    engine=m.engine,
                    checkpoint=m.weights.checkpoint,
                    weights_fingerprint=m.weights.fingerprint,
                    speaker_check=speaker_check,
                ).model_dump(mode="json")
            )

        return _stream_run(spec.run_id, body)

    @app.get("/run/{run_id}/stream")
    async def run_watch(run_id: str) -> StreamingResponse:
        """Re-attach to a run started by ``POST /run/stream``: the same NDJSON frames, from its first.

        Replays every frame the run has emitted so far (its first and its last ``MAX_BUFFERED_FRAMES``), then
        follows live ones until it ends with ``complete``, ``generated`` or ``error``. A run that already ended is
        replayed and the stream closes, so a client reads both cases the way it reads ``POST /run/stream``. ``404``
        for a run this process isn't running and hasn't run in the last ``FINISHED_TTL_S``: its report, if it
        finished, is at ``GET /report/{run_id}``. Several watchers may follow one run; one leaving affects nothing
        else.
        """
        log = run_logs.get(run_id)
        if log is None:
            raise HTTPException(
                status_code=404,
                detail=f"no running or recent run {run_id!r}; a finished run's report is at /report/{run_id}",
            )
        return _watch(run_id, log.follow())

    @app.post("/score")
    async def score(
        images: list[UploadFile] = File(..., description="the images to score, in order"),
        request_json: str = Form(..., alias="request", description="a ScoreRequest, as JSON"),
    ) -> ScoreResult:
        """Score caller-supplied images against an export's held-out references; store nothing.

        For a client that already has its images (argus-mint scoring a finished
        teaser against an identity's references, mint#51). The export's
        ``references/`` must not overlap its training images (400 naming the
        overlap), a requested scorer that can't run here is a 503, and so is a
        refused GPU lease. Read-only mode refuses it (403) like every write.
        """
        from argus_proof.evaluate import (
            EvaluateError,
            GpuUnavailable,
            ScorerUnavailable,
            prepare_scoring_image,
            score_files,
        )

        try:
            req = ScoreRequest.model_validate_json(request_json)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=f"invalid request: {exc}") from exc
        if not 1 <= len(images) <= MAX_SCORE_IMAGES:
            raise HTTPException(status_code=400, detail=f"send 1 to {MAX_SCORE_IMAGES} images, not {len(images)}")
        if req.crops is not None and len(req.crops) != len(images):
            raise HTTPException(
                status_code=400, detail=f"crops has {len(req.crops)} entries for {len(images)} images; one per image"
            )
        export_dir = _resolve_export(req.export)
        payloads: list[bytes] = []
        for upload in images:
            data = await upload.read(MAX_SCORE_BYTES + 1)
            if len(data) > MAX_SCORE_BYTES:
                raise HTTPException(status_code=413, detail=f"an image is over {MAX_SCORE_BYTES} bytes")
            payloads.append(data)
        filenames = [(u.filename or None) and u.filename[:255] for u in images]
        crops = req.crops or [None] * len(images)
        caller = f"score-{secrets.token_hex(4)}"

        def work() -> ScoreResult:
            with tempfile.TemporaryDirectory(prefix="proof-score-") as tmp:
                paths: list[Path] = []
                for i, (data, crop) in enumerate(zip(payloads, crops, strict=True)):
                    path = Path(tmp) / f"{i}.png"  # never the client's filename
                    try:
                        prepare_scoring_image(data, crop, path, max_side=MAX_RUN_SIDE)
                    except EvaluateError as exc:
                        raise EvaluateError(f"image {i}: {exc}") from exc
                    paths.append(path)
                return score_files(
                    paths,
                    export_dir=export_dir,
                    scorers=list(req.scorers),
                    target_category=req.target_category,
                    filenames=filenames,
                    crops=req.crops,
                    caller=caller,
                )

        try:
            return await run_in_threadpool(work)
        except (ScorerUnavailable, GpuUnavailable) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except EvaluateError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ValueError as exc:
            # A scorer broke its [0, 1] contract (a NaN embedding): say so, not a bare 500.
            logger.exception("score.failed", export=req.export)
            raise HTTPException(status_code=500, detail=f"scoring failed: {exc}") from exc

    @app.get("/reports")
    async def list_reports() -> dict[str, list[ReportSummary]]:
        """Digest of every stored report — the /proof run browser's index."""
        return {"reports": store.list()}

    @app.get("/report/{run_id}")
    async def get_report(run_id: str) -> EvalReport:
        """The full scored report for one run."""
        return _load_report(run_id)

    @app.put("/report/{run_id}")
    async def put_report(run_id: str, report: EvalReport) -> EvalReport:
        """Store (or overwrite) a scored report. ``run_id`` in the path must match
        the report body, so the stored filename can't drift from its contents."""
        if report.run_id != run_id:
            raise HTTPException(
                status_code=400,
                detail=f"run_id in path ({run_id!r}) != report.run_id ({report.run_id!r})",
            )
        try:
            store.save(report)
        except ProofError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return report

    @app.get("/report/{run_id}/manifest")
    def get_manifest(run_id: str) -> RunManifest:
        """The :class:`RunManifest` behind a report — checkpoint, VAE, LoRAs (each
        SHA256-pinned), sampling, prompt and seeds — so a client can carry a
        validated setup forward (e.g. studio's proof -> darkroom handoff).

        The report is the anchor: no report -> ``404``. The manifest lives in the
        run dir, which can be pruned while the report is kept; a report whose
        manifest is gone -> ``410 Gone``, so a client can tell "never existed"
        from "existed, setup no longer recoverable". Sync ``def``: file I/O runs
        in the threadpool.
        """
        _require_safe(run_id, "run_id")
        _load_report(run_id)
        run_dir = _runs_root() / safe_name(run_id, label="run_id")
        if not (run_dir / MANIFEST_NAME).is_file():
            raise HTTPException(
                status_code=410,
                detail=f"run {run_id!r} has a report but its run directory (and manifest) is no longer available",
            )
        try:
            manifest = load_manifest(run_dir)
        except EvaluateError as exc:
            raise HTTPException(status_code=400, detail=f"unreadable manifest for run {run_id!r}") from exc
        if manifest.run_id != run_id:
            # Never hand a client another run's setup under this run's name.
            raise HTTPException(
                status_code=400,
                detail=f"manifest in run dir {run_id!r} is for run {manifest.run_id!r}",
            )
        return manifest

    @app.get("/report/{run_id}/refined")
    async def get_refined(run_id: str) -> dict:
        """The passing subset in refined order (refined ranks first, best first)."""
        report = _load_report(run_id)
        return {"run_id": run_id, "images": [img.model_dump() for img in refined_ranking(report)]}

    @app.get("/report/{run_id}/image/{image_id}")
    async def get_image(run_id: str, image_id: str) -> FileResponse:
        """One generated image, addressed by ids resolved under the runs root.

        Both ids are validated against a strict filename charset and joined
        under ``$ARGUS_PROOF_RUNS_DIR/<run_id>/`` — no client-supplied path is
        ever resolved, so there is no traversal surface (``image_id`` is checked
        inside ``_serve_run_image``).
        """
        _require_safe(run_id, "run_id")
        return _serve_run_image(run_id, image_id)

    @app.get("/report/{run_id}/image_at/{index}")
    async def get_image_at(run_id: str, index: int) -> FileResponse:
        """One generated image addressed by its position in the report's image
        list — a seed-free URL for blind review (the by-id route embeds the seed
        as ``<run_id>-<seed>``). Resolves the id via the stored report so the
        same strict runs-root join applies.
        """
        _require_safe(run_id, "run_id")
        report = _load_report(run_id)
        if not 0 <= index < len(report.images):
            raise HTTPException(status_code=404, detail=f"no image at index {index} in run {run_id!r}")
        return _serve_run_image(run_id, report.images[index].image_id)

    @app.post("/report/{run_id}/hitl")
    async def review_report(run_id: str, request: HitlRequest) -> EvalReport:
        """Apply a reviewer's ratings + reject reasons and return the recomputed
        report (aggregate pass-rate and verdict fold the human decisions in)."""
        try:
            return await run_in_threadpool(store.review, run_id, request)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"no report for run {run_id!r}") from exc
        except ProofError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/report/{run_id}/refine")
    async def refine_report(run_id: str, request: RefinementRequest) -> EvalReport:
        """Apply a second-pass re-rank of the passing subset (1–5 + notes) and
        return the report with the refinement layer added — first-pass ratings,
        aggregate, and verdict are left unchanged. ``rank: null`` retracts."""
        try:
            return await run_in_threadpool(store.refine, run_id, request)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"no report for run {run_id!r}") from exc
        except ProofError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    if devmode:

        async def _require_confirm(request: Request) -> None:
            try:
                body = await request.json()
            except ValueError:
                body = None
            if body != _PURGE_CONFIRM:
                raise HTTPException(status_code=400, detail='the body must be {"confirm": "purge"}')

        def _remove_run_dir(run_id: str) -> bool:
            """Delete <runs_root>/<run_id>. The id is one safe segment, so the join
            cannot leave the runs root. A symlink is unlinked, not followed, so a
            purge can't reach outside through a link."""
            name = safe_name(run_id, label="run_id")
            path = _runs_root() / name
            if path.is_symlink():
                path.unlink()
                return True
            if path.is_dir():
                shutil.rmtree(path)
                return True
            return False

        @app.post("/purge/{run_id}")
        async def purge_run(run_id: str, request: Request) -> dict:
            """Delete one run: its report (with the HITL review and refinement
            stored in it) and its run dir (manifest + images). ``404`` when neither
            exists; a run dir without a report (a failed generation) is purgeable."""
            _require_safe(run_id, "run_id")
            await _require_confirm(request)
            _claim_run(run_id)  # 409 while generating; also blocks a new run on this id meanwhile

            def purge_one() -> dict:
                report = store.delete(run_id)
                run_dir = _remove_run_dir(run_id)
                run_logs.forget(run_id)  # its frames name images that are gone now
                if not (report or run_dir):
                    raise HTTPException(status_code=404, detail=f"no run {run_id!r}")
                return {"run_id": run_id, "report": report, "run_dir": run_dir}

            try:
                return await run_in_threadpool(purge_one)
            finally:
                _release_run(run_id)

        @app.post("/purge")
        async def purge_all(request: Request) -> dict[str, int]:
            """Delete every report and run dir. Refused (``409``) while any run is
            generating. Only entries with a valid run id are touched."""
            await _require_confirm(request)

            def purge_everything() -> dict[str, int]:
                removed = {"reports": 0, "run_dirs": 0}
                for run_id in store.run_ids():
                    if _is_safe_id(run_id) and store.delete(run_id):
                        removed["reports"] += 1
                root = _runs_root()
                if root.is_dir():
                    # nosemgrep: handler-scans-all - purge-all: visiting every run dir is the operation
                    for path in sorted(root.iterdir()):
                        if _is_safe_id(path.name) and _remove_run_dir(path.name):
                            removed["run_dirs"] += 1
                run_logs.forget()
                return removed

            # Claim the whole store rather than hold active_lock across the
            # deletes: _claim_run/_release_run take that lock on the event loop,
            # which would stall every request until the purge finished.
            with active_lock:
                if active_runs:
                    raise HTTPException(status_code=409, detail="a run is in progress")
                active_runs.add(_PURGING_ALL)
            try:
                return await run_in_threadpool(purge_everything)
            finally:
                _release_run(_PURGING_ALL)

    return app
