"""Pydantic models — the proof stage's data contract.

argus-proof is the last stage of the suite: it takes a trained LoRA plus the
curator export manifest it was trained from, generates a sample grid, scores it
(identity / quality / diversity / safety + HITL), and emits a pass/fail verdict
that loops back to improve curation, captioning, and training config.

This module defines the three versioned wire schemas everything else in the
suite reads and writes, mirroring the ``MANIFEST_VERSION`` discipline
argus-curator and argus-forge already use:

* :class:`RunManifest` — a fully reproducible generation run (checkpoint + VAE +
  LoRA(s) with SHA256 hashes, sampling params, prompt, seed-set, engine
  version, and a link back to the source export manifest / forge training run).
* :class:`EvalReport` — per-image and aggregate scores, HITL ratings, structured
  reject reasons, a pass/fail verdict, and the provenance of every scorer.
* :class:`RejectArchive` — the **metadata-only** shape for rejected/flagged
  outputs: params + scores + reasons, with **no image or thumbnail paths
  retained**. A reject is keyed by ``(run_id, seed)`` — the seed plus its
  :class:`RunManifest` reconstructs the image without ever storing it.

Every top-level model carries :data:`PROOF_VERSION`; a consumer refuses an
incompatible major (see :func:`check_proof_version`) instead of misreading it.
"""

from __future__ import annotations

import re
from typing import Annotated, Literal

from argus_cortex.moderation import ContentRating
from argus_cortex.taxonomy import TargetCategory
from argus_cortex.wire import check_version, make_versioned_base
from argus_cortex.wire import render_schema as _core_render_schema
from argus_cortex.wire import wire_schema as _core_wire_schema
from pydantic import BaseModel, ConfigDict, Field, RootModel, field_validator, model_validator

# Version of the proof wire contract (RunManifest / EvalReport / RejectArchive).
# Bump the minor for backward-compatible additions (a new optional field, a new
# scorer metric); bump the major for a breaking change to an existing field's
# shape or meaning. Every top-level model stamps it so a consumer can refuse an
# incompatible major instead of misreading it.
# 1.0: initial contract — reproducible RunManifest, per-image + aggregate
#      EvalReport with structured reject reasons, image-free RejectArchive.
# 1.1: additive — ImageScores.hitl_rater records who rated an image, so a report
#      can be split by rater for inter-rater reliability (issue #10).
# 1.2: additive — Refinement + ImageScores.refinement carry the optional
#      second-pass re-rank of the passing subset (issue #7).
# 1.3: additive — RejectReason.category attributes an unsafe flag to a policy
#      taxonomy category (violence/hate/self-harm/…) for moderation (issue #41).
# 1.4: additive — ReportSummary and the /run/stream frames (ScoringFrame,
#      CompleteFrame, the RunStreamFrame union) join the schema, and models only a
#      proof-side producer sends list their defaulted fields as required (the
#      payloads are unchanged; issue #58). SamplingParams.guidance carries Flux's
#      distilled guidance (issue #60).
# 1.5: additive — RunSpec.text_encoders / RunManifest.text_encoders pin the text
#      encoders a template loads (Flux's T5 + CLIP-L) by SHA256, like the VAE, and
#      GridConfig carries vae + text_encoders into the specs it expands (issue #77).
# 1.6: AcceptanceThresholds.unsafe_safety_floor defaults to 0.8 (was 0.5), and
#      "unsafe" is at or below it: an exposed score of at least 0.2 on NudeNet
#      640m (issue #84). The payload shape is unchanged.
# 1.7: additive — EvalReport.gate records the GateConfig the run was scored
#      with, so a HITL review that sends no gate re-judges the run under the same
#      thresholds and a retracted rating falls back to that gate's auto result.
# 1.8: additive — the ``likeness`` metric (MetricScores, GateConfig weights,
#      AcceptanceThresholds.min_likeness_mean; weight 0 by default): DINOv2 image-embedding similarity to
#      the held-out references, for subjects ArcFace can't see (issue #103).
#      ScorerProvenance.model_file pins a scorer's weights by SHA256.
# 1.9: additive — POST /score: ScoreRequest (with CropBox) in, ScoreResult
#      (ScoredImage rows, MetricScores means, ScorerProvenance) out. Scores
#      caller-supplied images against an export's held-out references (#103,
#      argus-mint#51).
# 1.10: additive — EvalReport.pose (PoseReport, with PoseComparison, PoseClosePair,
#      PoseCoverage, PoseDistanceQuantiles, PoseProvenance): run-level pose diversity
#      and pose-copying evidence from argus-puppet over HTTP (#122).
# 1.11: additive — AcceptanceThresholds.min_pose_diversity (off by default) and
#      .max_pose_cluster_share gate the pose block, and GateCheck.code carries a
#      run-level reason code (pose_collapse, pose_copying) without widening the
#      per-image RejectReasonCode, which a 1.10 reader would refuse (#122).
# 1.12: additive — PoseComparison.close_excess accepts [-1, 1]: it is a
#      difference of two shares, negative when outputs sit near training frames
#      less often than the training frames sit near each other. A 1.11 reader
#      refuses only that negative value. (Wrong: puppet clamps it at 0, so the
#      negative case never arrived; reverted in 1.20.)
# 1.13: additive — ScorerProvenance.extra_files pins the weights files a scorer
#      loaded beside model_file (InsightFace's face detector, CLIP-IQA+'s learned
#      prompts). Identity, CLIPScore and CLIP-IQA now fill model_file too (#105).
# 1.14: additive — speech runs through argus-echo (#118): SpeechRunSpec (with
#      SpeechReferenceSpec) in, SpeechRunManifest (SpeechPrompt, SpeechReference,
#      EchoImage, SpeechWeights, GeneratedClip) out.
# 1.15: additive — GeneratedFrame, a speech run's last /run/stream frame (type
#      "generated"; its clips and manifest are written, nothing is scored yet).
# 1.16: additive — EchoImage.runtime: the library versions echo's /health reports
#      (echo 0.3.0+), so a speech run records the stack that spoke it.
# 1.17: additive — RunManifest.proof_release and SpeechRunManifest.proof_release: the argus-proof release that
#      ran the run (proof_version is the wire, not the release), so the demo tape names the release that ran
#      rather than the one installed when the tape is built (#164). None in manifests written before 1.17.
# 1.18: additive — AcceptanceThresholds.max_pose_cluster_share is optional (None = unset). Set on its own it turns
#      the pose gate on (it used to be ignored without min_pose_diversity); unset with min_pose_diversity set, the
#      ceiling is DEFAULT_MAX_POSE_CLUSTER_SHARE (0.75), as before.
# 1.19: additive — the suite's content rating (argus-cortex's rate_content: safe,
#      suggestive, explicit), recorded beside the safety metric and never gated on:
#      ImageScores.content_rating, ScoredImage.content_rating, and
#      AggregateScores.content_ratings, the count of rated images per rating.
# 1.20: breaking — PoseComparison.close_excess is back in [0, 1], reverting 1.12's widening. puppet clamps it
#      (max(0, close_share - baseline)) and argus-cortex's pose_wire, the contract, makes it a Unit, so a negative
#      value never arrived; proof now validates puppet's /compare reply with that model (#217). Every value proof
#      has written fits, so no stored report changes. A reader built against 1.12–1.19 that accepted a negative
#      value now sees a reply outside [0, 1] as "not checked".
# 1.21: additive — EvalReport.leak (LeakReport, with LeakMatch and LeakCluster): the training-face leak check, each
#      output face's nearest training identity by ArcFace cosine (#122). AcceptanceThresholds.max_leak gates its
#      worst output (off by default; run-level code face_leak), and RunScorerName gains "leak".
# 1.22: SpeechRunSpec.checkpoint is constrained to a safe relative checkpoint name (no path traversal, absolute
#      paths, backslashes, drive prefixes, or control characters; max 256 chars). Treated as a security bug fix,
#      not a wire break, so no major bump.
# 1.23: additive — PoseReport.unmeasurable, .collapsed, and .copying carry proof's own pose assessment (the
#      measurability rules, the default 0.75 cluster-share collapse cut-off, and the pose-copying excess test) so
#      downstream UIs read the server's verdict instead of duplicating acceptance.py.
# Since 1.7, GateConfig rejects ``weights`` / ``hard_gates`` keys that aren't a
# MetricScores field. Such a key never matched a score, so its weight or gate
# silently never applied; a payload that used one now fails validation instead.
# Treated as a bug fix, not a wire break, so no major bump.
PROOF_VERSION = "1.23"

# Majors of the proof contract this build understands. Refuse anything else up
# front rather than deserialize it into the wrong shape.
SUPPORTED_PROOF_MAJORS: tuple[str, ...] = ("1",)

# For models only a proof-side producer sends — proof's server and CLI, or a
# remote engine speaking the proof wire — and no client authors: a defaulted
# field is always in the payload, so the wire schema lists it as required.
# Validation is unaffected (a stored report from an older proof still loads
# with its defaults). A model a client also builds (RunSpec, the configs,
# SamplingParams / RejectReason inside a request) must not use this, since a
# client may leave its defaulted fields out; ProgressEvent doesn't either, as
# frames are sent with ``exclude_none``. ``PUT /report`` takes an EvalReport,
# but only to store one a proof produced, so the report tree carries the flag.
# tests/test_schema.py pins which models carry it.
RESPONSE_ONLY = ConfigDict(json_schema_serialization_defaults_required=True)

# Title of the emitted JSON Schema (schema/proof-wire.schema.json).
WIRE_TITLE = "argus-proof wire contract"


class ProofError(RuntimeError):
    """A user-facing failure: incompatible schema, bad input, malformed run."""


# The version machinery is shared suite-wide via argus-cortex; proof supplies its
# own field name, version, and error type so a version mismatch is a ProofError.
def check_proof_version(version: str) -> None:
    """Raise :class:`ProofError` if *version*'s major is not supported."""
    check_version(version, SUPPORTED_PROOF_MAJORS, label="proof_version", error=ProofError)


# A lowercase hex SHA256 digest. Carried on every model file so a RunManifest
# pins the exact weights it was generated with, not just a filename that can be
# swapped underneath it. The pattern surfaces in the emitted JSON schema.
Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$", description="lowercase hex SHA256 digest")]

# Base for the three top-level wire models: stamps ``proof_version`` and refuses
# an incompatible major (as a ProofError) on construction and model_validate.
_Versioned = make_versioned_base(
    "proof_version", PROOF_VERSION, SUPPORTED_PROOF_MAJORS, label="proof_version", error=ProofError
)


# ---------------------------------------------------------------------------
# RunManifest — a fully reproducible generation run
# ---------------------------------------------------------------------------


class ModelRef(BaseModel):
    """A model file pinned by content: how the engine names it + its SHA256.

    ``name`` is what the generation engine loads (e.g. a ComfyUI checkpoint
    filename); ``sha256`` is the real identity, so a manifest can't drift if the
    file behind the name changes.
    """

    model_config = RESPONSE_ONLY

    name: str
    sha256: Sha256


class LoRARef(ModelRef):
    """A LoRA applied during generation, as recorded in a resolved run: a
    :class:`ModelRef` (name pinned by SHA256) plus its weight."""

    weight: float = 1.0


class LoRASpec(BaseModel):
    """A LoRA to apply, as *requested* — name + weight, before the file is hashed.

    The request-time counterpart of :class:`LoRARef`: a :class:`RunSpec` names a
    LoRA by filename; the backend resolves it to a file, hashes it, and records
    the resulting :class:`LoRARef` in the :class:`RunManifest`.
    """

    name: str
    weight: float = 1.0


class SamplingParams(BaseModel):
    """The sampler knobs that, with the seed-set, make a run reproducible."""

    sampler: str
    scheduler: str
    steps: int = Field(gt=0)
    cfg: float
    # Flux's distilled guidance (a template's ``$guidance`` slot, a FluxGuidance
    # node). None: not used — SDXL has no such knob. Same field as argus-darkroom's.
    guidance: float | None = Field(default=None, ge=0)
    clip_skip: int = 1
    width: int = Field(gt=0)
    height: int = Field(gt=0)


class RunManifest(_Versioned):
    """A fully reproducible generation run: everything needed to recreate it.

    ``seeds`` is the seed strategy made concrete — a single fixed seed for a
    within-checkpoint sweep is a one-element list; a fixed seed-set (so seed luck
    averages out across a cross-checkpoint comparison) is an N-element list.
    Each generated image is identified by ``(run_id, seed)``.

    ``source_manifest`` links back to the curator export ``manifest.jsonl`` the
    LoRA was trained from, and ``training_run_id`` (optional) is the forge
    ``training_run_id`` / ``RunEvent.run_id`` join key when the LoRA came through
    the suite rather than being supplied ad hoc.
    """

    model_config = RESPONSE_ONLY

    run_id: str
    base_checkpoint: ModelRef
    vae: ModelRef | None = None
    # The text encoders a template loads separately from the checkpoint (Flux: T5, then CLIP-L), in slot order.
    text_encoders: list[ModelRef] = Field(default_factory=list)
    loras: list[LoRARef] = Field(default_factory=list)
    sampling: SamplingParams
    prompt: str
    negative_prompt: str = ""
    seeds: list[int] = Field(min_length=1)
    engine: str
    engine_version: str
    source_manifest: str | None = None
    source_manifest_version: str | None = None
    training_run_id: str | None = None
    created_at: str | None = None
    # The argus-proof release that ran this (``argus_proof.__version__``); ``proof_version`` is the wire. None in a
    # manifest written before wire 1.17, or by a remote engine that doesn't stamp it.
    proof_release: str | None = None


# ---------------------------------------------------------------------------
# Generation — the request a backend runs and what it produces
# ---------------------------------------------------------------------------


class RunSpec(BaseModel):
    """A generation request: what to generate, before a backend resolves it.

    The prompt-grid builder (issue #3) emits a list of these; a
    :class:`~argus_proof.backends.base.GenBackend` turns one into images plus the
    resolved :class:`RunManifest`. Models are named (not yet hashed): the backend
    resolves each name to a file and records its SHA256 in the manifest.

    ``seeds`` is the seed strategy made concrete — one fixed seed for a
    within-checkpoint sweep, or a fixed seed-set (so seed luck averages out) for
    a cross-checkpoint comparison. One image is produced per seed.

    ``text_encoders`` fill a template's ``$text_encoder`` / ``$text_encoder_2`` …
    slots in order (Flux: T5, then CLIP-L); the slots and the list must match one
    for one, like LoRAs.
    """

    run_id: str
    base_checkpoint: str
    vae: str | None = None
    text_encoders: list[str] = Field(default_factory=list)
    loras: list[LoRASpec] = Field(default_factory=list)
    sampling: SamplingParams
    prompt: str
    negative_prompt: str = ""
    seeds: list[int] = Field(min_length=1)
    source_manifest: str | None = None
    source_manifest_version: str | None = None
    training_run_id: str | None = None


class GeneratedImage(BaseModel):
    """One image a backend produced, ready to be scored.

    ``image_id`` is the opaque handle scores reference; ``(run_id, seed)`` is the
    reproducible key. ``pnginfo`` is the metadata read back from the PNG the
    engine embedded (ComfyUI PNGInfo), so the recorded params can be checked
    against what actually rendered rather than trusted blind.
    """

    image_id: str
    run_id: str
    seed: int
    path: str
    width: int
    height: int
    pnginfo: dict[str, str] = Field(default_factory=dict)


class BackendCapabilities(BaseModel):
    """What a generation backend can do — its capability descriptor.

    Lets a caller pick or validate a backend without hard-coding which one it
    is: swapping backends is a config change, not a code change.
    """

    name: str
    supports_seed_set: bool = True
    max_loras: int | None = None  # None = unbounded
    reads_pnginfo: bool = False
    streams_progress: bool = False


ProgressType = Literal["start", "progress", "image", "done", "error"]


class ProgressEvent(BaseModel):
    """One NDJSON progress line streamed during generation (suite convention).

    ``type`` selects which fields matter: ``start`` sets ``total`` (images to
    make); ``progress`` sets ``completed``/``total``; ``image`` sets ``seed`` +
    ``image_id`` as each finishes; ``done`` closes the run; ``error`` carries a
    failure ``message``.
    """

    run_id: str
    type: ProgressType
    message: str | None = None
    seed: int | None = None
    image_id: str | None = None
    completed: int | None = None
    total: int | None = None


# ---------------------------------------------------------------------------
# Prompt grid — the matrix of runs that systematically probes a LoRA
# ---------------------------------------------------------------------------


class GridAxes(BaseModel):
    """The inner axes a grid sweeps, shared by a single grid and an experiment.

    :class:`GridConfig` adds the base checkpoint + sampler that a single grid
    fixes; :class:`~argus_proof.experiment.ExperimentMatrix` instead varies those
    as outer factors and inherits these axes unchanged — so a new axis added here
    reaches both, rather than being declared (and forwarded) twice.

    * ``lora_checkpoints`` — the LoRA(s) to sweep; supply saved epoch checkpoints
      here to find the under/overtrained sweet spot (cheap, no retrain).
    * ``lora_weights`` — the weight sweep (e.g. 0.6–1.0); optimal weight varies
      per checkpoint and interacts with overtraining.
    * ``token_axes`` — variable tokens (setting/wardrobe/pose …) combined into
      Monte-Carlo combos appended to each base prompt, capped by
      ``max_token_combos`` and sampled deterministically from ``combo_seed`` so
      token effects stay attributable.
    * ``flexibility_prompts`` — off-distribution prompts that require a novel
      attribute, to catch an overfit LoRA that only reproduces its training set.
    """

    lora_checkpoints: list[str] = Field(min_length=1)
    lora_weights: list[float] = Field(default_factory=lambda: [1.0], min_length=1)
    negative_prompt: str = ""
    seeds: list[int] = Field(min_length=1)
    token_axes: dict[str, list[str]] = Field(default_factory=dict)
    max_token_combos: int | None = Field(default=None, ge=1)
    max_base_prompts: int | None = Field(default=None, ge=1)
    flexibility_prompts: list[str] = Field(default_factory=list)
    combo_seed: int = 0
    seconds_per_image: float = 6.0  # rough SDXL @ ~30 steps; basis for the GPU-hour estimate
    run_id_prefix: str = "proof"
    source_manifest: str | None = None
    source_manifest_version: str | None = None
    training_run_id: str | None = None


class GridConfig(GridAxes):
    """One grid: the :class:`GridAxes` under a **fixed** base checkpoint + sampler.

    Base prompts come from the export's captions (the zeroshot caption variant,
    falling back to the training ``.txt`` sidecar). Those are multiplied across
    the inherited axes into a deterministic, reproducible set of
    :class:`RunSpec`s; a control ``seeds`` set is shared by every run so seed luck
    can't skew a comparison.
    """

    base_checkpoint: str
    sampling: SamplingParams
    # Model files every run in the grid loads besides the checkpoint and LoRA. Callers fill them
    # from the checkpoint family's defaults (workflow.model_defaults) when a run doesn't name them.
    vae: str | None = None
    text_encoders: list[str] = Field(default_factory=list)


class GridEstimate(BaseModel):
    """The up-front count + GPU-hour estimate reported before any generation.

    ``axes`` breaks the grid down (how many checkpoints × weights × prompts ×
    seeds) so a caller sees why the count is what it is before committing GPU.
    """

    model_config = RESPONSE_ONLY

    n_runs: int
    n_images: int
    seconds_per_image: float
    est_gpu_seconds: float
    est_gpu_hours: float
    axes: dict[str, int] = Field(default_factory=dict)


class GridPlan(BaseModel):
    """A fully enumerated grid: the runs to generate plus their cost estimate."""

    model_config = RESPONSE_ONLY

    run_id_prefix: str
    estimate: GridEstimate
    specs: list[RunSpec] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# EvalReport — per-image + aggregate scores, verdict, provenance
# ---------------------------------------------------------------------------

# The automated scoring axes proof computes (phases 2 & 4). Kept as a shared
# shape so a per-image row and the aggregate means line up field-for-field.
# All optional: a scorer that didn't run leaves its field None rather than
# reporting a fabricated zero.


class MetricScores(BaseModel):
    """The scoring axes for one image (or their means, in the aggregate).

    Every field is optional so an axis whose scorer did not run stays ``None``
    instead of a misleading ``0.0``. Semantics: ``identity`` similarity to the
    reference face (higher = closer), ``likeness`` whole-image embedding
    similarity to the reference set (any subject: a masked or non-human
    character, a scene), ``clip_score`` prompt adherence, ``aesthetic``
    an IQA/aesthetic score, ``preference`` an ImageReward/HPS-style score, and
    ``safety`` a safety score.
    """

    model_config = RESPONSE_ONLY

    identity: float | None = None
    likeness: float | None = None
    clip_score: float | None = None
    aesthetic: float | None = None
    preference: float | None = None
    safety: float | None = None


# Structured reject reasons — a closed vocabulary so downstream stats can group
# rejects by cause instead of parsing free text. ``note`` carries the detail.
RejectReasonCode = Literal[
    "identity_mismatch",  # doesn't look like the subject
    "prompt_mismatch",  # ignored / contradicted the prompt
    "low_quality",  # blurry, low IQA, compression artifacts
    "anatomy",  # hands, faces, limbs, proportions
    "artifact",  # rendering artifacts / glitches
    "duplicate",  # near-duplicate of another output
    "overfit",  # reproduced training data, failed a flexibility prompt
    "unsafe",  # failed safety evaluation
    "other",  # see note
]


class RejectReason(BaseModel):
    """One structured reason an image was rejected or flagged.

    ``category`` optionally attributes an ``unsafe`` reject to a policy-taxonomy
    slug (violence / hate / self_harm / weapons / sexual …, see
    :mod:`argus_proof.moderation`), so a reviewer's flag can be sliced by category
    rather than lumped into one "unsafe". Kept a free ``str`` (not a Literal) so
    the taxonomy can evolve without a wire-contract break.
    """

    code: RejectReasonCode
    category: str | None = None
    note: str | None = None

    @field_validator("category")
    @classmethod
    def _normalize_category(cls, v: str | None) -> str | None:
        # Normalise formatting (case / hyphen / whitespace) so a flag of "Self-Harm" or
        # "self harm" files under the same slug as the taxonomy's "self_harm" instead of
        # a bucket that matches nothing. Still a free str (not Literal-restricted) so the
        # taxonomy can evolve without a wire-contract break (#41).
        # A blank form field ("" / "   ") is no category, not an empty-string bucket;
        # runs of separators collapse, so "self - harm" is "self_harm", not "self___harm".
        if v is None:
            return None
        slug = re.sub(r"[\s_-]+", "_", v.strip().lower()).strip("_")
        return slug or None


class Refinement(BaseModel):
    """A second-pass refined rating for one image (the optional refinement stage).

    A finer 1–5 re-rank of the images that *already passed* the quality stage,
    with free-text ``notes`` — a **separate layer** from the first-pass
    ``hitl_rating``/``reject_reasons`` (it never overwrites them), so both the
    original verdict and the refined ordering are retained. ``rater`` records who
    refined it.
    """

    model_config = RESPONSE_ONLY

    rank: int = Field(ge=1, le=5)
    notes: str | None = None
    rater: str | None = None


class ImageScores(BaseModel):
    """Per-image scores for one generated sample, keyed by ``(run_id, seed)``.

    ``image_id`` is an opaque handle for the report to reference; the durable,
    reproducible key is ``seed`` (with the run's :class:`RunManifest`).
    ``hitl_rating`` is a 1–5 star human rating when review has happened;
    ``hitl_rater`` records who gave it (an opaque rater id) so a report can be
    split per rater for inter-rater reliability. ``refinement`` is the optional
    second-pass re-rank over the passing subset, kept distinct from the first pass.
    """

    model_config = RESPONSE_ONLY

    image_id: str
    seed: int
    metrics: MetricScores = Field(default_factory=MetricScores)
    # The suite's content rating of the image (argus-cortex's rate_content over NudeNet's detections): "explicit"
    # is the same reading that makes ``metrics.safety`` unsafe; "suggestive" (a covered intimate class) is one the
    # safety number does not show. Recorded only: no gate or acceptance check reads it. None when no NudeNet
    # detector rated the image.
    content_rating: ContentRating | None = None
    hitl_rating: int | None = Field(default=None, ge=1, le=5)
    hitl_rater: str | None = None
    reject_reasons: list[RejectReason] = Field(default_factory=list)
    # None = undecided (routed to HITL by the gate); True/False = auto pass/fail.
    passed: bool | None = None
    # Near-duplicate group id; images sharing an id collapse to one unit for the
    # pass-rate math. None when no deduper ran (each image is its own group).
    duplicate_group: int | None = None
    # Optional second-pass refinement over the passing subset (see Refinement).
    refinement: Refinement | None = None


class AggregateScores(BaseModel):
    """Run-level roll-up: counts, pass rate, mean of each metric axis, diversity.

    ``pass_rate`` is computed over near-duplicate *groups*, not raw frames, so a
    cluster of Monte-Carlo near-dups counts once: ``n_passed / n_groups``.
    ``n_groups`` equals ``n_images`` when no deduper ran.
    """

    model_config = RESPONSE_ONLY

    n_images: int = Field(ge=0)
    n_passed: int = Field(ge=0)
    pass_rate: float = Field(ge=0.0, le=1.0)
    means: MetricScores = Field(default_factory=MetricScores)
    # Number of near-dup groups the pass-rate is computed over; the scorer always
    # sets it (equal to n_images when no deduper ran). Optional only for callers
    # that build an AggregateScores by hand.
    n_groups: int | None = Field(default=None, ge=0)
    # Groups the gate routed to human review (composite in the middle band).
    n_needs_hitl: int = Field(default=0, ge=0)
    # Output variety in [0,1] (higher = more varied); None if not measured.
    diversity: float | None = None
    # How many images have each content rating (every rating is a key, in order; frames, not near-dup groups).
    # None when no image was rated. Informational: the verdict does not read it.
    content_ratings: dict[ContentRating, int] | None = None


class ScorerProvenance(BaseModel):
    """Where a score came from: the scorer, its version, and the model it used.

    Recorded for every scorer that contributed to an :class:`EvalReport` so a
    result is auditable and reproducible — a score is only as trustworthy as the
    model and version that produced it.
    """

    model_config = RESPONSE_ONLY

    name: str
    metric: str
    version: str | None = None
    model: str | None = None
    # The weights file the scorer loaded, pinned by SHA256 as a RunManifest pins its
    # models. None when the scorer has none it can pin, or never loaded it this run.
    model_file: ModelRef | None = None
    # Any further weights files it loaded, pinned the same way: InsightFace's face
    # detector beside its ArcFace recogniser, CLIP-IQA+'s prompts beside its CLIP.
    extra_files: list[ModelRef] = Field(default_factory=list)


class Verdict(BaseModel):
    """The automated pass/fail decision for a run, with the reasons behind it.

    ``passed`` reflects the automated scoring alone (groups that auto-passed).
    ``pending`` is True when the run hasn't cleared the bar yet but un-reviewed
    HITL groups could still push it over once rated — so a caller can tell
    "failed" apart from "not judged yet" instead of reading a premature fail.
    """

    model_config = RESPONSE_ONLY

    passed: bool
    pending: bool = False
    reasons: list[str] = Field(default_factory=list)


class GateConfig(BaseModel):
    """Thresholds that route each image to auto-pass / auto-fail / needs-HITL.

    An automated pre-pass so humans only rate the borderline band (HITL doesn't
    scale to every image). Scorers return a normalised score in ``[0, 1]``
    (higher = better); the gate takes a ``weights``-weighted mean of the metrics
    present (curator's weighted ``score_breakdown`` pattern) into a composite:
    ``composite >= auto_pass`` → pass, ``<= auto_fail`` → fail, between → HITL.
    ``hard_gates`` are absolute per-metric floors (e.g. a minimum identity) that
    fail an image regardless of composite. A run passes when its group pass-rate
    reaches ``run_pass_rate``.

    ``safety`` is in the default composite weights so an unsafe image is dragged
    down once safety scoring lands (Phase 4); for a true veto, add ``safety`` to
    ``hard_gates`` with your scorer's floor — the composite alone can let a
    high-quality-but-unsafe image through.
    """

    weights: dict[str, float] = Field(
        default_factory=lambda: {
            "identity": 1.0,
            # 0: uncalibrated DINOv2 cosine (its threshold comes from the mint pilot), so it
            # acts only through min_likeness_mean, a hard gate or an explicit weight (#103).
            "likeness": 0.0,
            "clip_score": 1.0,
            "aesthetic": 1.0,
            "preference": 1.0,
            "safety": 1.0,
        }
    )
    auto_pass: float = Field(default=0.7, ge=0.0, le=1.0)
    auto_fail: float = Field(default=0.4, ge=0.0, le=1.0)
    hard_gates: dict[str, float] = Field(default_factory=dict)
    run_pass_rate: float = Field(default=0.75, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_band(self) -> GateConfig:
        if self.auto_fail > self.auto_pass:
            raise ValueError(f"auto_fail ({self.auto_fail}) must be <= auto_pass ({self.auto_pass})")
        return self

    @field_validator("weights", "hard_gates")
    @classmethod
    def _known_metrics(cls, v: dict[str, float]) -> dict[str, float]:
        # A misspelt or renamed metric would never match a score, so its weight or
        # hard gate would silently never apply.
        unknown = sorted(set(v) - set(MetricScores.model_fields))
        if unknown:
            raise ValueError(f"unknown metric(s) {unknown}; expected one of {sorted(MetricScores.model_fields)}")
        return v


# ---------------------------------------------------------------------------
# Pose — run-level pose diversity and pose-copying evidence (argus-puppet, #122)
# ---------------------------------------------------------------------------


class PoseCoverage(BaseModel):
    """How many usable poses carry each coarse label (argus-puppet's rule-based labels)."""

    model_config = RESPONSE_ONLY

    stance: dict[str, int] = Field(default_factory=dict)
    arms: dict[str, int] = Field(default_factory=dict)
    facing: dict[str, int] = Field(default_factory=dict)


class PoseDistanceQuantiles(BaseModel):
    """Quantiles of nearest-neighbour pose distances (torso units) over ``n`` poses."""

    model_config = RESPONSE_ONLY

    n: int = Field(ge=1)
    p01: float
    p10: float
    p50: float
    p90: float


class PoseClosePair(BaseModel):
    """An output whose pose is a close match to one training frame: a pointer for an
    image-level check, not evidence of copying on its own (the same pose is not the
    same frame). ``training_frame`` is the frame's path relative to the curator
    export, or its file name when it lives outside it; ``training_sha256`` names it
    exactly."""

    model_config = RESPONSE_ONLY

    image_id: str
    training_frame: str
    training_sha256: Sha256
    distance: float = Field(ge=0.0)


class PoseComparison(BaseModel):
    """The run's poses against its training set's (argus-puppet ``POST /compare``).

    ``close_share`` is the share of eligible outputs within ``threshold`` of a
    training frame; ``baseline_close_share`` is the same statistic inside the
    training set (leave-one-out), and ``close_excess`` how far the first exceeds
    the second, ``max(0, close_share - baseline_close_share)``: the run-level
    copying signal. A pose-conditioned generator shows a high excess by
    design, so it is evidence for review, never a reject. ``training_diversity``
    and ``training_largest_cluster_share`` describe the training set itself, so a
    collapse onto a pose the training set is dominated by reads as a dataset
    problem. Every statistic puppet could not define is ``None``.
    """

    model_config = RESPONSE_ONLY

    training_frames: int = Field(ge=0)
    output_count: int = Field(ge=0)
    matched_count: int = Field(ge=0)
    reference_count: int = Field(ge=0)
    close_eligible: int = Field(ge=0)
    close_share: float | None = Field(default=None, ge=0.0, le=1.0)
    baseline_eligible: int = Field(ge=0)
    baseline_close_share: float | None = Field(default=None, ge=0.0, le=1.0)
    # In [0, 1] (wire 1.20): argus-cortex's pose_wire.PoseSetComparison is the bound for every puppet-derived field
    # here, and test_scorers_pose checks the limits still agree with it (#217).
    close_excess: float | None = Field(default=None, ge=0.0, le=1.0)
    output_nn_distance: PoseDistanceQuantiles | None = None
    reference_nn_distance: PoseDistanceQuantiles | None = None
    coverage_divergence: float | None = Field(default=None, ge=0.0, le=1.0)
    reference_coverage: PoseCoverage | None = None
    training_diversity: float | None = Field(default=None, ge=0.0, le=1.0)
    training_largest_cluster_share: float | None = Field(default=None, ge=0.0, le=1.0)
    threshold: float = Field(ge=0.0)
    n_close: int = Field(default=0, ge=0)
    # At most POSE_MAX_CLOSE_PAIRS, closest first; n_close counts them all.
    close_pairs: list[PoseClosePair] = Field(default_factory=list)


class PoseProvenance(BaseModel):
    """Which argus-puppet produced the pose block, with what parameters, and what
    was not checked. Never the service's URL."""

    model_config = RESPONSE_ONLY

    puppet_version: str | None = None  # puppet's wire version
    package_version: str | None = None  # the argus-puppet release
    pose_model: str | None = None
    detector_model: str | None = None
    params: dict[str, float] = Field(default_factory=dict)  # puppet's MetricParams, as it reported them
    # "compared: N frames", or why the training set was not compared ("not checked: ...").
    training: str | None = None
    not_checked: list[str] = Field(default_factory=list)


# When a pose block measures enough of the run to be read (argus-puppet docs/metrics.md, "Suggested gate").
POSE_MIN_USABLE = 10
POSE_MIN_USABLE_SHARE = 0.5
POSE_MIN_COMPARABLE_SHARE = 0.8
# Pose-copying evidence: outputs closer to training frames than the frames are to each other, on enough poses.
POSE_COPYING_MIN_EXCESS = 0.1
POSE_COPYING_MIN_ELIGIBLE = 20


class PoseReport(BaseModel):
    """Run-level pose diversity of the outputs (argus-puppet ``POST /stats`` on each
    image's primary person), and, when the training export is readable here, the
    comparison with the training frames' poses.

    ``count`` is every output image of the run; ``posed`` those puppet returned a
    pose for (``partial`` when fewer); ``usable`` those with a usable primary pose.
    A number puppet could not measure is ``None``, never ``0.0``.
    ``largest_cluster_medoids`` names the image(s) at the centre of the largest pose
    cluster(s), so a collapse says which pose the outputs collapsed onto.
    ``unmeasurable``, ``collapsed`` and ``copying`` carry proof's own default pose
    assessment (matching :mod:`argus_proof.acceptance`) so UIs do not duplicate it.
    """

    model_config = RESPONSE_ONLY

    count: int = Field(ge=0)
    posed: int = Field(ge=0)
    partial: bool = False
    failed_images: list[str] = Field(default_factory=list)
    usable: int | None = Field(default=None, ge=0)
    comparable_share: float | None = Field(default=None, ge=0.0, le=1.0)
    diversity: float | None = Field(default=None, ge=0.0, le=1.0)
    mean_pairwise_distance: float | None = Field(default=None, ge=0.0)
    cluster_count: int | None = Field(default=None, ge=0)
    largest_cluster_share: float | None = Field(default=None, ge=0.0, le=1.0)
    largest_cluster_medoids: list[str] = Field(default_factory=list)
    coverage: PoseCoverage | None = None
    comparison: PoseComparison | None = None
    provenance: PoseProvenance = Field(default_factory=PoseProvenance)
    unmeasurable: str | None = None
    collapsed: bool | None = None
    copying: bool | None = None

    def refresh_assessment(self) -> PoseReport:
        """Compute ``unmeasurable``, ``collapsed`` and ``copying`` from this report's fields."""
        why = _pose_unmeasurable_reason(self)
        self.unmeasurable = why
        if why is not None:
            self.collapsed = None
            self.copying = None
            return self
        self.collapsed = (
            self.largest_cluster_share is not None and self.largest_cluster_share >= DEFAULT_MAX_POSE_CLUSTER_SHARE
        )
        cmp = self.comparison
        if (
            cmp is not None
            and cmp.close_excess is not None
            and cmp.close_eligible >= POSE_COPYING_MIN_ELIGIBLE
            and cmp.baseline_eligible >= POSE_COPYING_MIN_ELIGIBLE
        ):
            self.copying = cmp.close_excess >= POSE_COPYING_MIN_EXCESS
        else:
            self.copying = None
        return self

    @model_validator(mode="after")
    def _populate_assessment(self) -> PoseReport:
        return self.refresh_assessment()


def _pose_unmeasurable_reason(pose: PoseReport) -> str | None:
    if pose.usable is None:
        why = pose.provenance.not_checked[0] if pose.provenance.not_checked else "puppet returned no set stats"
        return f"pose not measured: {why}"
    if pose.usable < POSE_MIN_USABLE:
        return f"{pose.usable} usable pose(s), need at least {POSE_MIN_USABLE}"
    if pose.count == 0 or pose.usable / pose.count < POSE_MIN_USABLE_SHARE:
        return f"{pose.usable}/{pose.count} images have a usable pose, need at least {POSE_MIN_USABLE_SHARE:.0%}"
    if pose.comparable_share is None or pose.comparable_share < POSE_MIN_COMPARABLE_SHARE:
        share = "unknown" if pose.comparable_share is None else f"{pose.comparable_share:.2f}"
        return f"comparable pose share {share}, need at least {POSE_MIN_COMPARABLE_SHARE:.2f}"
    if pose.diversity is None or pose.largest_cluster_share is None:
        return "pose diversity not measured"
    return None


# ---------------------------------------------------------------------------
# Leak — does an output reproduce one real person from the training set? (#122)
# ---------------------------------------------------------------------------


class LeakMatch(BaseModel):
    """One output face and the training face closest to it (ArcFace cosine, higher = more alike).

    ``training_image`` is that face's image relative to the curator export (its file name when it lives outside
    it), and ``training_sha256`` names it exactly. ``cluster`` is the training identity the face belongs to, and
    ``cluster_size`` how many training images that identity has: a leak traced to an over-represented person.
    """

    model_config = RESPONSE_ONLY

    image_id: str
    similarity: float = Field(ge=-1.0, le=1.0)
    training_image: str
    training_sha256: Sha256
    cluster: int = Field(ge=0)
    cluster_size: int = Field(ge=1)


class LeakCluster(BaseModel):
    """A training identity (faces grouped by ArcFace cosine) that at least one output face came closest to."""

    model_config = RESPONSE_ONLY

    cluster: int = Field(ge=0)
    size: int = Field(ge=1)
    # The cluster's first training image, relative to the export: the person to look at.
    example: str
    n_matched: int = Field(ge=1)
    max_similarity: float = Field(ge=-1.0, le=1.0)


class LeakReport(BaseModel):
    """The training-face leak check: how close each output face comes to a real person in the training set.

    Every face in the training export (sampled to at most ``training_images``) is embedded with ArcFace and grouped
    into identities at ``cluster_threshold``; each output's largest face is matched to its nearest training face.
    ``max_similarity`` is the run's worst output, the number the ``max_leak`` gate reads: one output that is one
    real person is the failure, however low the mean. ``matches`` has every output with a face, closest first.
    ``largest_cluster_share`` is the share of training faces in the biggest identity, the imbalance that predicts a
    leak. A number that wasn't measured is ``None``, never ``0.0``; ``training`` and ``not_checked`` say why.
    """

    model_config = RESPONSE_ONLY

    count: int = Field(ge=0)
    model: str | None = None
    cluster_threshold: float = Field(ge=-1.0, le=1.0)
    # "compared: N training images", or why the training set was not compared ("not checked: ...").
    training: str | None = None
    training_images: int | None = Field(default=None, ge=0)
    training_faces: int | None = Field(default=None, ge=0)
    training_clusters: int | None = Field(default=None, ge=0)
    largest_cluster_share: float | None = Field(default=None, ge=0.0, le=1.0)
    faces: int | None = Field(default=None, ge=0)
    max_similarity: float | None = Field(default=None, ge=-1.0, le=1.0)
    median_similarity: float | None = Field(default=None, ge=-1.0, le=1.0)
    matches: list[LeakMatch] = Field(default_factory=list)
    clusters: list[LeakCluster] = Field(default_factory=list)
    not_checked: list[str] = Field(default_factory=list)


class EvalReport(_Versioned):
    """Scored evaluation of a generation run: per-image + aggregate + verdict.

    Links to its :class:`RunManifest` by ``run_id`` rather than embedding it, so
    the run dir stays the single source of truth for generation params.
    """

    model_config = RESPONSE_ONLY

    run_id: str
    images: list[ImageScores] = Field(default_factory=list)
    aggregate: AggregateScores
    scorers: list[ScorerProvenance] = Field(default_factory=list)
    verdict: Verdict
    created_at: str | None = None
    # The gate the images were judged with; None on a report from before 1.7,
    # where the default GateConfig is the only fallback.
    gate: GateConfig | None = None
    # Run-level pose diversity / copying evidence from argus-puppet; None when no
    # puppet is configured (ARGUS_PROOF_PUPPET_URL) or on a report from before 1.10. A
    # top-level field, so a HITL re-roll of the aggregate keeps it.
    pose: PoseReport | None = None
    # The training-face leak check (#122); None when it didn't run (no InsightFace here, deselected, or a report
    # from before 1.21).
    leak: LeakReport | None = None


class ReportSummary(BaseModel):
    """A one-line digest of a stored report for the /proof run browser.

    Everything the list view needs without shipping every per-image row: the
    verdict, the group-collapsed pass-rate, and how many groups still await
    human review. Sent by ``GET /reports`` and the ``complete`` stream frame.
    """

    model_config = RESPONSE_ONLY

    run_id: str
    passed: bool
    pending: bool
    pass_rate: float
    n_images: int
    n_groups: int | None = None
    n_needs_hitl: int = 0
    # How many images carry a second-pass refinement (issue #35's rollup), so the
    # run browser can show refinement coverage without shipping per-image rows.
    n_refined: int = 0
    created_at: str | None = None


# ---------------------------------------------------------------------------
# /run/stream — the NDJSON frames a live evaluation streams
# ---------------------------------------------------------------------------


class ScoringFrame(BaseModel):
    """Generation finished; scoring ``n_images`` images has started."""

    model_config = RESPONSE_ONLY

    run_id: str
    type: Literal["scoring"] = "scoring"
    n_images: int


class CompleteFrame(BaseModel):
    """The run is scored and its report stored; ``report`` is its digest."""

    model_config = RESPONSE_ONLY

    run_id: str
    type: Literal["complete"] = "complete"
    report: ReportSummary


class GeneratedFrame(BaseModel):
    """A speech run's last frame (#118): its clips and ``manifest.json`` are written; nothing is scored yet (#119).

    ``weights_fingerprint`` is echo's fingerprint of the weights every clip was spoken by.
    """

    model_config = RESPONSE_ONLY

    run_id: str
    type: Literal["generated"] = "generated"
    modality: Literal["speech"] = "speech"
    n_clips: int = Field(ge=0)
    engine: str
    checkpoint: str | None = None
    weights_fingerprint: Sha256
    speaker_check: str


class RunStreamFrame(RootModel):
    """One NDJSON line of ``POST /run/stream``, discriminated by ``type``.

    Generation streams :class:`ProgressEvent` frames (``start`` / ``progress`` /
    ``image`` / ``done``), then a :class:`ScoringFrame`, then either a
    :class:`CompleteFrame` or a ``ProgressEvent`` of type ``error``. A speech run
    (``modality: speech``) has no scoring yet: it ends with a :class:`GeneratedFrame`
    (or an ``error``) after its ``done``.
    """

    root: Annotated[ProgressEvent | ScoringFrame | CompleteFrame | GeneratedFrame, Field(discriminator="type")]


# ---------------------------------------------------------------------------
# POST /score — caller-supplied images scored against an export's references
# ---------------------------------------------------------------------------

# Ceiling on one POST /score request (images per request), shared by the server and the request model.
MAX_SCORE_IMAGES = 16

ReferenceScorerName = Literal["identity", "likeness"]
# The scorers a run can pick (score_images(scorers=...), /run/stream's RunRequest.scorers): the
# default per-image set plus run-level pose and the training-face leak check. Phash dedup and diversity always run: the pass rate
# counts their groups.
RunScorerName = Literal["identity", "likeness", "clip_score", "aesthetic", "safety", "pose", "leak"]


class CropBox(BaseModel):
    """A box in an uploaded image's own pixels (after its EXIF orientation is applied).

    Only this region is scored, e.g. a teaser's character rather than its
    background. It must lie inside the image.
    """

    x: int = Field(ge=0)
    y: int = Field(ge=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)


class ScoreRequest(BaseModel):
    """The JSON ``request`` part of a ``POST /score`` multipart body.

    ``export`` names a curator export under the exports root: its
    ``references/`` are the held-out set the images are scored against, and its
    training images are what those references must not overlap. ``scorers``
    picks the reference scorers to run: ``likeness`` (DINOv2, any subject) and/or
    ``identity`` (ArcFace, human faces; it only measures ``identity`` runs, so it
    reads ``None`` for any other ``target_category``). ``crops``, when given, has
    one entry per uploaded image in upload order (``null`` scores the whole image).
    """

    export: str
    scorers: list[ReferenceScorerName] = Field(min_length=1, max_length=2)
    target_category: TargetCategory = "identity"
    crops: list[CropBox | None] | None = Field(default=None, max_length=MAX_SCORE_IMAGES)

    @field_validator("scorers")
    @classmethod
    def _unique(cls, v: list[str]) -> list[str]:
        if len(set(v)) != len(v):
            raise ValueError(f"scorers repeats a name: {v}")
        return v


class ScoredImage(BaseModel):
    """One uploaded image's scores. ``index`` is its position in the upload;
    ``filename`` echoes the client's name for it (never used as a path)."""

    model_config = RESPONSE_ONLY

    index: int
    filename: str | None = None
    crop: CropBox | None = None
    metrics: MetricScores
    # The suite's content rating (see ImageScores.content_rating); None when NudeNet did not rate the image.
    content_rating: ContentRating | None = None


class ScoreResult(_Versioned):
    """What ``POST /score`` returns. Nothing is stored.

    ``means`` averages each metric over the images that have it (``None`` when
    none do). ``scorers`` records each scorer that ran, with its model and pinned
    weights (``model_file``), plus a ``held-out-references`` row saying which
    overlap check ran.
    """

    model_config = RESPONSE_ONLY

    images: list[ScoredImage]
    means: MetricScores
    n_images: int
    scorers: list[ScorerProvenance] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Acceptance gate — the CI-consumable pass/fail verdict against thresholds
# ---------------------------------------------------------------------------


# The pose-collapse ceiling when the pose gate is on and no max_pose_cluster_share is given.
DEFAULT_MAX_POSE_CLUSTER_SHARE = 0.75


class AcceptanceThresholds(BaseModel):
    """Declared thresholds a run must clear to be accepted (the CI gate, #12).

    Turns "was this LoRA/dataset good enough?" into an automatable yes/no. Each
    check runs only when its threshold is set; ``min_pass_rate`` is **on by
    default** (set it ``None`` to skip), the rest default off. If no check is
    configured the gate rejects rather than accept on zero evidence.
    ``min_pass_rate_ci_lower`` is the stricter, small-N-safe version of
    ``min_pass_rate`` — the Wilson lower bound must clear it, so a lucky 3/3
    doesn't pass a bar that 300/400 would. ``max_unsafe_rate`` counts an image
    unsafe when its ``safety`` metric is at or below ``unsafe_safety_floor`` or
    it carries an ``unsafe`` reject reason. The default 0.8 is an exposed score
    of at least 0.2 on NudeNet 640m (``safety.UNSAFE_SAFETY_FLOOR``, #84).
    """

    min_pass_rate: float | None = Field(default=0.75, ge=0.0, le=1.0)
    min_pass_rate_ci_lower: float | None = Field(default=None, ge=0.0, le=1.0)
    min_identity_mean: float | None = Field(default=None, ge=0.0, le=1.0)
    min_likeness_mean: float | None = Field(default=None, ge=0.0, le=1.0)
    max_unsafe_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    unsafe_safety_floor: float = Field(default=0.8, ge=0.0, le=1.0)
    confidence: float = Field(default=0.95, gt=0.0, lt=1.0)
    # The pose-collapse gate (#122), off by default: its thresholds are calibrated on
    # synthetic poses only. When on, a run whose pose block isn't measurable fails it.
    min_pose_diversity: float | None = Field(default=None, ge=0.0, le=1.0)
    # A largest pose cluster at or above it is a collapse. Setting it turns the pose gate on too (with no diversity
    # floor); unset, the gate uses DEFAULT_MAX_POSE_CLUSTER_SHARE when min_pose_diversity turns it on.
    max_pose_cluster_share: float | None = Field(default=None, gt=0.0, le=1.0)
    # The training-face leak gate (#122), off by default: not calibrated on a real run yet. The run's worst output
    # face must sit under this ArcFace cosine to its nearest training face; an unmeasured leak block fails it.
    max_leak: float | None = Field(default=None, ge=0.0, le=1.0)


class GateCheck(BaseModel):
    """One threshold check's outcome, with the actual value vs the threshold."""

    model_config = RESPONSE_ONLY

    name: str
    passed: bool
    actual: float | None = None
    threshold: float | None = None
    detail: str = ""
    # A run-level reason code (``pose_collapse``, ``pose_copying``, ``face_leak``), kept apart from
    # the per-image RejectReasonCode so older readers still load the report.
    code: str | None = None


class GateResult(BaseModel):
    """The overall accept/reject decision — ``passed`` iff every check passed."""

    model_config = RESPONSE_ONLY

    passed: bool
    checks: list[GateCheck] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# RejectArchive — metadata-only archival of rejected / flagged outputs
# ---------------------------------------------------------------------------


class RejectRecord(BaseModel):
    """One rejected/flagged output, described without retaining its image.

    Keyed by ``(run_id, seed)``: the seed plus the run's :class:`RunManifest`
    reconstructs the exact image on demand, so nothing about the pixels needs to
    be stored. There is deliberately no path, thumbnail, or image field here —
    that is the whole point of the archive.
    """

    model_config = RESPONSE_ONLY

    run_id: str
    seed: int
    metrics: MetricScores = Field(default_factory=MetricScores)
    hitl_rating: int | None = Field(default=None, ge=1, le=5)
    reasons: list[RejectReason] = Field(default_factory=list)
    # Who flagged/rated it, when a human was in the loop (for inter-rater analysis).
    rater_id: str | None = None


class RejectArchive(_Versioned):
    """Metadata-only archive of rejected/flagged outputs — zero image references.

    ``manifests`` (keyed by ``run_id``) carries the full generation params for
    every run a record came from, so the archive is self-describing: you can see
    exactly what produced a bad output without keeping the output itself. Both
    :class:`RunManifest` and :class:`RejectRecord` are image-free by
    construction, so the archive retains no image or thumbnail paths.
    """

    model_config = RESPONSE_ONLY

    manifests: dict[str, RunManifest] = Field(default_factory=dict)
    records: list[RejectRecord] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Speech — sample grids of utterances generated through argus-echo (#118)
# ---------------------------------------------------------------------------

# Ceilings on one speech run: every item is one synthesis (prompt x reference x seed).
MAX_SPEECH_PROMPTS = 64
MAX_SPEECH_REFERENCES = 32
MAX_SPEECH_ITEMS = 512
# echo's seed range (numpy's legacy seed range).
MAX_SPEECH_SEED = 2**32 - 1
SpeechSeed = Annotated[int, Field(ge=0, le=MAX_SPEECH_SEED)]
EchoEngine = Literal["xtts", "qwen"]
# Safe relative checkpoint identifier for argus-echo's /admin/load (e.g. "forge/run 7"):
# slash-separated non-empty segments, never ".", "..", leading/trailing "/", backslashes, colons, or control chars.
_CHECKPOINT_SEG = r"(?:[^./\\:\x00-\x1f\x7f]|\.[^./\\:\x00-\x1f\x7f]|\.\.[^/\\:\x00-\x1f\x7f])[^/\\:\x00-\x1f\x7f]*"
CHECKPOINT_NAME_PATTERN = rf"^{_CHECKPOINT_SEG}(?:/{_CHECKPOINT_SEG})*$"
_CHECKPOINT_NAME_RE = re.compile(CHECKPOINT_NAME_PATTERN)
MAX_CHECKPOINT_NAME_LEN = 256
CheckpointName = Annotated[
    str, Field(min_length=1, max_length=MAX_CHECKPOINT_NAME_LEN, pattern=CHECKPOINT_NAME_PATTERN)
]


def validate_checkpoint_name(value: str) -> str:
    """Validate a relative fine-tune checkpoint identifier (no traversal, absolute paths, or control characters)."""
    if (
        not value
        or len(value) > MAX_CHECKPOINT_NAME_LEN
        or not _CHECKPOINT_NAME_RE.fullmatch(value)
        or any(not seg.strip() for seg in value.split("/"))
    ):
        raise ValueError(
            "checkpoint must be a non-empty relative name without '..', backslashes, colons, or control characters"
        )
    return value


class SpeechReferenceSpec(BaseModel):
    """One held-out reference clip a speech run clones a voice from, as requested.

    Read from the held-out curator speech export (its ``speech_manifest.jsonl`` row):
    ``path`` is where the clip is readable on this host, ``rel_path`` its path inside
    that export. The backend hashes the clip into the manifest's :class:`SpeechReference`.
    """

    ref_id: str = Field(pattern=r"^r[0-9]{1,3}$")
    path: str
    rel_path: str
    transcript: str = ""
    speaker_label: str | None = None
    speaker_cluster: str | None = None
    language: str | None = None
    accent: str | None = None


class SpeechRunSpec(BaseModel):
    """A speech generation request: every prompt in every reference voice, at every seed.

    ``checkpoint`` names the fine-tune echo loads (``POST /admin/load``) from its checkpoint
    root; ``None`` is the engine's stock weights, which is also how a baseline run is asked
    for. ``source_manifest`` is the training export's ``speech_manifest.jsonl`` and
    ``references_manifest`` the held-out export's.
    """

    run_id: str
    engine: EchoEngine
    checkpoint: CheckpointName | None = None
    language: str = Field(default="en", min_length=2, max_length=16)

    @field_validator("checkpoint")
    @classmethod
    def _valid_checkpoint(cls, v: str | None) -> str | None:
        return None if v is None else validate_checkpoint_name(v)

    prompts: list[str] = Field(min_length=1, max_length=MAX_SPEECH_PROMPTS)
    references: list[SpeechReferenceSpec] = Field(min_length=1, max_length=MAX_SPEECH_REFERENCES)
    seeds: list[SpeechSeed] = Field(min_length=1)
    source_manifest: str | None = None
    references_manifest: str | None = None
    training_run_id: str | None = None

    @model_validator(mode="after")
    def _grid_fits(self) -> SpeechRunSpec:
        n = len(self.prompts) * len(self.references) * len(self.seeds)
        if n > MAX_SPEECH_ITEMS:
            raise ValueError(f"{n} utterances (prompts x references x seeds) is over the {MAX_SPEECH_ITEMS} cap")
        if len({r.ref_id for r in self.references}) != len(self.references):
            raise ValueError("references repeat a ref_id")
        if any(not p.strip() for p in self.prompts):
            raise ValueError("a prompt is empty")
        return self


class SpeechPrompt(BaseModel):
    """One prompt of a speech run, by position: ``index`` is what each clip's ``prompt_index`` points at."""

    model_config = RESPONSE_ONLY

    index: int = Field(ge=0)
    text: str


class SpeechReference(BaseModel):
    """A reference clip as a speech run used it: where it sits in the held-out export, pinned by SHA256."""

    model_config = RESPONSE_ONLY

    ref_id: str
    rel_path: str
    sha256: Sha256
    transcript: str = ""
    speaker_label: str | None = None
    speaker_cluster: str | None = None
    language: str | None = None
    accent: str | None = None


class EchoImage(BaseModel):
    """The echo engine image a speech run generated on.

    ``version`` and ``revision`` are what echo's ``/health`` ``image`` reports (``None`` for a
    local build); ``tag`` is the image reference proof was configured with (``ARGUS_PROOF_ECHO_IMAGE``),
    since a running container can't report its own digest. ``runtime`` is what to compare before claiming two runs
    should give the same audio.
    """

    model_config = RESPONSE_ONLY

    tag: str | None = None
    version: str | None = None
    revision: str | None = None
    # The library versions that shape the audio, as echo's /health ``image.runtime`` reports them (echo 0.3.0+):
    # ``python``, ``torch``, ``cuda``, ``cudnn`` and the engine's own (``coqui-tts``, ``qwen-tts``, ``transformers`` …),
    # ``None`` for one that isn't installed. Two builds of one revision can differ here; ``None`` before echo 0.3.0.
    runtime: dict[str, str | None] | None = None


class SpeechWeights(BaseModel):
    """The weights every clip of a speech run was generated with, pinned by SHA256.

    ``fingerprint`` is echo's weights fingerprint over ``files`` (sha256 of the sorted
    ``name:sha256`` lines; echo's docs/api.md), checked against every clip's response.
    ``model`` is Qwen's slot (``base`` speaks clones); ``None`` on XTTS.
    """

    model_config = RESPONSE_ONLY

    checkpoint: str | None = None
    model: str | None = None
    fingerprint: Sha256
    files: list[ModelRef] = Field(min_length=1)


class GeneratedClip(BaseModel):
    """One utterance a speech run produced: prompt ``prompt_index`` in reference ``ref_id``'s voice at ``seed``.

    ``item_id`` is the clip's handle (its WAV is ``<item_id>.wav`` in the run dir, never a
    client-supplied path); ``sha256`` pins the audio, so a re-run's clip can be compared byte for
    byte. ``device`` is where XTTS ran it (``cpu`` or its GPU device; ``None`` on Qwen).
    """

    model_config = RESPONSE_ONLY

    item_id: str
    run_id: str
    prompt_index: int = Field(ge=0)
    ref_id: str
    seed: int
    path: str
    sha256: Sha256
    sample_rate: int = Field(gt=0)
    duration_s: float = Field(ge=0)
    device: str | None = None


class SpeechRunManifest(_Versioned):
    """A fully reproducible speech run: the engine, its weights, the prompts, the references and the seeds.

    Every clip is ``(prompt_index, ref_id, seed)``, generated through echo's
    ``/synthesise/stream`` (``route``). Reproducing a clip byte for byte also needs the same GPU
    model and the same torch/engine library versions (echo's docs/api.md, Reproducibility).
    """

    model_config = RESPONSE_ONLY

    run_id: str
    modality: Literal["speech"] = "speech"
    engine: str
    image: EchoImage
    weights: SpeechWeights
    route: Literal["/synthesise/stream"] = "/synthesise/stream"
    language: str
    prompts: list[SpeechPrompt] = Field(min_length=1)
    references: list[SpeechReference] = Field(min_length=1)
    seeds: list[int] = Field(min_length=1)
    clips: list[GeneratedClip] = Field(default_factory=list)
    source_manifest: str | None = None
    references_manifest: str | None = None
    training_run_id: str | None = None
    created_at: str | None = None
    proof_release: str | None = None  # as RunManifest.proof_release


# Models that make up the HTTP/CLI wire contract, in schema order. Consumers
# (argus-studio) codegen against the emitted schema/proof-wire.schema.json.
WIRE_MODELS: tuple[type[BaseModel], ...] = (
    ModelRef,
    LoRARef,
    LoRASpec,
    SamplingParams,
    RunManifest,
    RunSpec,
    GeneratedImage,
    BackendCapabilities,
    ProgressEvent,
    GridConfig,
    GridEstimate,
    GridPlan,
    MetricScores,
    RejectReason,
    Refinement,
    ImageScores,
    AggregateScores,
    ScorerProvenance,
    Verdict,
    GateConfig,
    PoseCoverage,
    PoseDistanceQuantiles,
    PoseClosePair,
    PoseComparison,
    PoseProvenance,
    PoseReport,
    LeakMatch,
    LeakCluster,
    LeakReport,
    EvalReport,
    ReportSummary,
    ScoringFrame,
    CompleteFrame,
    GeneratedFrame,
    RunStreamFrame,
    CropBox,
    ScoreRequest,
    ScoredImage,
    ScoreResult,
    AcceptanceThresholds,
    GateCheck,
    GateResult,
    RejectRecord,
    RejectArchive,
    SpeechReferenceSpec,
    SpeechRunSpec,
    SpeechPrompt,
    SpeechReference,
    EchoImage,
    SpeechWeights,
    GeneratedClip,
    SpeechRunManifest,
)


def wire_schema() -> dict:
    """Combined JSON Schema for proof's wire contract (all WIRE_MODELS)."""
    return _core_wire_schema(WIRE_MODELS, title=WIRE_TITLE)


def render_wire_schema() -> str:
    """The canonical committed-schema string (sorted, indented, newline-terminated).

    Delegates to argus_cortex.wire.render_schema so proof's ``schema`` /
    ``schema --check`` formatting stays identical to the rest of the suite.
    """
    return _core_render_schema(WIRE_MODELS, title=WIRE_TITLE)
