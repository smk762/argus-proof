"""argus-proof CLI — ``inspect``, ``run``, ``score``, ``report``, ``serve`` and friends.

The eval verbs wire the library together: ``run`` expands a prompt grid from a
curator export and generates it through the configured backend
(``$PROOF_BACKEND``), ``score`` turns a run dir into a stored
:class:`~argus_proof.models.EvalReport`, ``report`` browses stored reports, and
``inspect`` summarises an export or run dir. ``gate`` / ``recommend`` /
``experiment`` / ``explore`` / ``schema`` / ``serve`` operate on those artifacts.
"""

from __future__ import annotations

import logging
import shlex
import sys
from pathlib import Path
from typing import get_args

import structlog
from argus_cortex import settings

try:
    import typer
    from typer import Argument, Option
except ImportError as _exc:  # pragma: no cover
    print("CLI requires: pip install argus-proof[cli]", file=sys.stderr)
    raise SystemExit(1) from _exc

app = typer.Typer(
    name="argus-proof",
    help="Post-training LoRA evaluation: generate samples and score them against the curated dataset.",
    no_args_is_help=True,
)


@app.callback()
def _cli(verbose: bool = Option(False, "--verbose", "-v", help="Show info/debug logs")) -> None:
    """Keep stdout clean for --json output; ``serve`` re-enables info logs.

    Logs go to stderr at every level: structlog's default factory prints to
    stdout, where a warning would corrupt a ``--json`` payload.
    """
    # Shared values (HF_TOKEN, a peer's ARGUS_<PEER>_URL) may live in the suite file (argus_cortex.settings); copy
    # them into the environment where a variable is unset, for the code and libraries that read os.environ.
    settings.apply()
    level = logging.DEBUG if verbose else logging.WARNING
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(level), logger_factory=_stderr_logger)


def _stderr_logger(*_args: object) -> structlog.PrintLogger:
    # Resolve sys.stderr per logger rather than once at configure time, so a
    # swapped stream (a test runner, a redirect) is honoured, never a closed one.
    return structlog.PrintLogger(file=sys.stderr)


def _load_model(path: Path, model_cls, label: str):  # noqa: ANN001, ANN202 - generic pydantic loader
    """Load a pydantic model from JSON at *path*, exiting 2 with a message on failure."""
    from argus_proof.models import ProofError

    try:
        return model_cls.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, ProofError) as exc:
        typer.echo(f"cannot read {label} {path}: {exc}", err=True)
        raise typer.Exit(2) from exc


def _load_report(report_json: Path):  # noqa: ANN202 - EvalReport imported lazily
    """Load a scored EvalReport, exiting 2 with a message if it can't be read."""
    from argus_proof.models import EvalReport

    return _load_model(report_json, EvalReport, "EvalReport")


def _echo_progress(event) -> None:  # noqa: ANN001 - ProgressEvent, imported lazily by callers
    """Print a backend ProgressEvent as a compact CLI line."""
    if event.type == "image":
        typer.echo(f"  seed {event.seed}: {event.image_id}")
    elif event.type == "error":
        typer.echo(f"  error: {event.message}", err=True)


def _echo_report(rep) -> None:  # noqa: ANN001 - EvalReport, imported lazily by callers
    """The human digest of a scored report: verdict line + one line per image."""
    agg, verdict = rep.aggregate, rep.verdict
    status = "PENDING" if verdict.pending else ("PASSED" if verdict.passed else "FAILED")
    groups = agg.n_groups if agg.n_groups is not None else agg.n_images
    typer.echo(
        f"{rep.run_id}: {status} — pass rate {agg.pass_rate:.0%} "
        f"({agg.n_passed}/{groups} groups, {agg.n_images} images, {agg.n_needs_hitl} need review)"
    )
    for reason in verdict.reasons:
        typer.echo(f"  reason: {reason}")
    if rep.pose is not None:
        typer.echo(f"  pose: {_pose_line(rep.pose)}")
    if rep.leak is not None:
        typer.echo(f"  leak: {_leak_line(rep.leak)}")
    for img in rep.images:
        mark = "?" if img.passed is None else ("+" if img.passed else "-")
        rating = f" hitl={img.hitl_rating}" if img.hitl_rating is not None else ""
        rejects = f" rejects={','.join(r.code for r in img.reject_reasons)}" if img.reject_reasons else ""
        typer.echo(f"  [{mark}] {img.image_id} (seed {img.seed}){rating}{rejects}")


def _pose_line(pose) -> str:  # noqa: ANN001 - PoseReport, imported lazily by callers
    """One line for the run-level pose block."""

    def num(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.2f}"

    usable = "?" if pose.usable is None else str(pose.usable)
    line = (
        f"diversity {num(pose.diversity)}, largest cluster {num(pose.largest_cluster_share)} "
        f"({usable}/{pose.count} usable{', partial' if pose.partial else ''})"
    )
    if pose.comparison is not None:
        line += f", close excess vs training {num(pose.comparison.close_excess)}"
    if pose.provenance.not_checked:
        line += f"; not checked: {pose.provenance.not_checked[0]}"
    return line


def _leak_line(leak) -> str:  # noqa: ANN001 - LeakReport, imported lazily by callers
    """One line for the run-level training-face leak block."""
    if leak.max_similarity is None:
        why = leak.not_checked[0] if leak.not_checked else (leak.training or "not measured")
        return f"not measured ({why})"
    worst = leak.matches[0]
    return (
        f"worst output face {leak.max_similarity:.2f} (median {leak.median_similarity:.2f}) to a training face: "
        f"{worst.image_id} -> {worst.training_image} ({worst.cluster_size} image(s) of that person); "
        f"{leak.faces}/{leak.count} output faces, {leak.training_faces} training faces in "
        f"{leak.training_clusters} identities"
    )


@app.command()
def inspect(
    path: Path = Argument(..., help="A proof run dir (manifest.json) or a curator export dir (manifest.jsonl)"),
) -> None:
    """Summarise a proof run dir or a curator export dir."""
    from argus_proof.backends.base import FAILURE_NAME, MANIFEST_NAME
    from argus_proof.evaluate import EvaluateError, discover_images, load_manifest
    from argus_proof.grid import read_export_prompts

    # A failed run has failed.json in place of a manifest: load_manifest reports why.
    if (path / MANIFEST_NAME).is_file() or (path / FAILURE_NAME).is_file():
        try:
            manifest = load_manifest(path)
            images = discover_images(path, manifest)
        except EvaluateError as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(2) from exc
        typer.echo(f"run {manifest.run_id} — {manifest.engine} {manifest.engine_version}")
        typer.echo(f"  checkpoint: {manifest.base_checkpoint.name} ({manifest.base_checkpoint.sha256[:12]}…)")
        for lora_ref in manifest.loras:
            typer.echo(f"  lora: {lora_ref.name} @ {lora_ref.weight} ({lora_ref.sha256[:12]}…)")
        typer.echo(f"  prompt: {manifest.prompt}")
        typer.echo(f"  seeds: {', '.join(str(s) for s in manifest.seeds)} — {len(images)} image(s) on disk")
        if manifest.source_manifest:
            typer.echo(f"  source export: {manifest.source_manifest}")
        return

    if path.is_dir():
        prompts = read_export_prompts(path)
        if prompts:
            typer.echo(f"export {path} — {len(prompts)} base prompt(s)")
            for prompt in prompts[:5]:
                typer.echo(f"  {prompt[:100]}{'…' if len(prompt) > 100 else ''}")
            if len(prompts) > 5:
                typer.echo(f"  … and {len(prompts) - 5} more")
            return
        typer.echo(f"{path} has no {MANIFEST_NAME}, captions, or .txt sidecars — not a run or export dir", err=True)
        raise typer.Exit(2)

    typer.echo(f"{path} is not a directory", err=True)
    raise typer.Exit(2)


@app.command()
def run(
    lora: str = Argument(..., help="Trained LoRA, named as the engine loads it (e.g. subject.safetensors)"),
    export: Path = Argument(..., help="Curator export dir the LoRA was trained from (prompt source)"),
    checkpoint: str = Option(..., "--checkpoint", "-c", help="Base checkpoint, named as the engine loads it"),
    out: Path | None = Option(None, "--out", "-o", help="Runs root (default $ARGUS_PROOF_RUNS_DIR or ./runs)"),
    weight: list[float] = Option([1.0], "--weight", "-w", help="LoRA weight(s) to sweep (repeatable)"),
    seed: list[int] = Option([1, 2, 3], "--seed", "-s", help="Control seed-set, one image per seed (repeatable)"),
    prompt: str | None = Option(None, "--prompt", help="Explicit prompt (skips the export's captions)"),
    negative: str = Option("", "--negative", help="Negative prompt"),
    max_prompts: int = Option(1, "--max-prompts", min=1, help="Base prompts to take from the export"),
    steps: int = Option(25, min=1),
    cfg: float | None = Option(None, help="CFG scale (default: the checkpoint family's — SDXL 7, Flux 1)"),
    sampler: str | None = Option(None, help="Sampler (default: SDXL dpmpp_2m, Flux euler)"),
    scheduler: str | None = Option(None, help="Scheduler (default: SDXL karras, Flux simple)"),
    guidance: float | None = Option(
        None, min=0, help="Flux guidance, the template's $guidance slot (default: Flux 3.5)"
    ),
    no_guidance: bool = Option(
        False, "--no-guidance", help="Send no guidance, even for a Flux checkpoint (a template with no $guidance slot)"
    ),
    width: int = Option(1024, min=64),
    height: int = Option(1024, min=64),
    clip_skip: int = Option(1),
    vae: str | None = Option(
        None, help="VAE file (template needs a $vae slot; default: Flux ae, SDXL the checkpoint's)"
    ),
    text_encoder: list[str] | None = Option(
        None,
        "--text-encoder",
        help="Text encoder file, repeat in slot order (default: Flux t5xxl_fp8_e4m3fn + clip_l, SDXL none)",
    ),
    backend: str | None = Option(None, "--backend", help="Override $PROOF_BACKEND (comfyui/diffusers/a1111/remote)"),
    prefix: str = Option("proof", "--run-prefix", help="run_id prefix for the generated runs"),
    fail_fast: bool = Option(
        False, "--fail-fast", help="Stop at the first failed run instead of generating the rest of the grid"
    ),
) -> None:
    """Generate a sample grid from a trained LoRA via the configured backend.

    A run that fails (after the backend's own retries) leaves a ``failed.json`` in
    its run dir and the grid carries on; the command exits 1 at the end, naming
    every failed run. ``--fail-fast`` stops at the first failure instead.
    """
    from argus_cortex.fs import PathRefused, safe_name

    from argus_proof.backends import BackendError
    from argus_proof.backends.base import clear_failed, mark_failed
    from argus_proof.backends.workflow import model_defaults, sampling_defaults
    from argus_proof.evaluate import EvaluateError, backend_from_env, runs_root
    from argus_proof.grid import GridError, build_grid, read_export_prompts
    from argus_proof.models import GridConfig, SamplingParams

    try:
        safe_name(prefix)
    except PathRefused:
        typer.echo(f"invalid --run-prefix {prefix!r}: use letters, digits, '.', '_' or '-'", err=True)
        raise typer.Exit(2) from None
    if no_guidance and guidance is not None:
        typer.echo("--guidance and --no-guidance are mutually exclusive", err=True)
        raise typer.Exit(2)

    try:
        base_prompts = [prompt] if prompt else read_export_prompts(export)
    except GridError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc
    defaults = sampling_defaults(checkpoint)  # by the checkpoint's family folder
    models = model_defaults(checkpoint)
    export_manifest = export / "manifest.jsonl"
    config = GridConfig(
        base_checkpoint=checkpoint,
        vae=vae if vae is not None else models["vae"],
        text_encoders=text_encoder or models["text_encoders"],
        lora_checkpoints=[lora],
        lora_weights=weight,
        sampling=SamplingParams(
            sampler=sampler if sampler is not None else defaults["sampler"],
            scheduler=scheduler if scheduler is not None else defaults["scheduler"],
            steps=steps,
            cfg=cfg if cfg is not None else defaults["cfg"],
            guidance=None if no_guidance else guidance if guidance is not None else defaults["guidance"],
            clip_skip=clip_skip,
            width=width,
            height=height,
        ),
        negative_prompt=negative,
        seeds=seed,
        max_base_prompts=max_prompts,
        run_id_prefix=prefix,
        source_manifest=str(export_manifest) if export_manifest.is_file() else None,
    )

    try:
        plan = build_grid(config, base_prompts)
        engine = backend_from_env(backend)
    except (GridError, EvaluateError, BackendError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc

    est = plan.estimate
    typer.echo(f"grid: {est.n_runs} run(s), {est.n_images} image(s), est. {est.est_gpu_hours:.2f} GPU-hours")

    out_root = runs_root(out)
    done: list[str] = []
    failed: list[tuple[str, str]] = []
    for spec in plan.specs:
        run_dir = out_root / spec.run_id
        typer.echo(f"[{spec.run_id}] generating {len(spec.seeds)} image(s) -> {run_dir}")
        try:
            result = engine.generate(spec, run_dir, progress=_echo_progress)
        except BackendError as exc:
            typer.echo(f"[{spec.run_id}] failed: {exc}", err=True)
            try:
                mark_failed(run_dir, spec.run_id, str(exc))
            except OSError as write_exc:
                typer.echo(f"[{spec.run_id}] cannot record the failure in {run_dir}: {write_exc}", err=True)
            failed.append((spec.run_id, str(exc)))
            if fail_fast:
                break
            continue
        clear_failed(run_dir)
        done.append(spec.run_id)
        typer.echo(f"[{spec.run_id}] done: {len(result.images)} image(s)")

    if done:
        typer.echo(f"score with: argus-proof score {out_root / done[0]}")
    if failed:
        skipped = len(plan.specs) - len(done) - len(failed)
        tail = f", {skipped} not attempted (--fail-fast)" if skipped else ""
        typer.echo(f"{len(failed)} of {len(plan.specs)} run(s) failed{tail}:", err=True)
        for run_id, error in failed:
            typer.echo(f"  {run_id}: {error}", err=True)
        raise typer.Exit(1)


@app.command()
def score(
    run_dir: Path = Argument(..., help="Proof run dir containing manifest.json + generated samples"),
    references: Path | None = Option(
        None,
        "--references",
        help="Held-out reference image dir for identity and likeness scoring (must not overlap training)",
    ),
    reports_dir: Path | None = Option(None, "--reports-dir", help="Report store (default $ARGUS_PROOF_REPORTS_DIR)"),
    save: bool = Option(True, "--save/--no-save", help="Persist the report into the report store"),
    json_out: bool = Option(False, "--json", help="Print the full EvalReport JSON to stdout"),
    require_scorers: list[str] | None = Option(
        None,
        "--require-scorers",
        help="Metrics whose scorer must be available and have the inputs it needs (identity and likeness: "
        "--references), else exit 2 (repeatable or comma-separated, e.g. "
        "identity,likeness,clip_score,aesthetic,safety,pose,leak)",
    ),
    scorers: list[str] | None = Option(
        None,
        "--scorers",
        help="Score only these metrics (repeatable or comma-separated, same names as --require-scorers); "
        "phash dedup and diversity always run. Default: all",
    ),
    target_category: str = Option(
        "identity",
        "--target-category",
        help="The run's target category: ArcFace identity scores only an identity run, so a non-face subject "
        "(a scene, a helmeted or non-human character) leaves identity empty",
    ),
) -> None:
    """Score a generated run into an EvalReport: identity, likeness, quality, diversity, safety, pose, leak.

    A default scorer that can't run here (its extra isn't installed, or its service
    isn't configured) leaves its metric empty; that is warned about on stderr, and
    ``--require-scorers`` turns it into a refusal.
    """
    from argus_cortex.taxonomy import TargetCategory

    from argus_proof.evaluate import (
        EvaluateError,
        all_reporting_scorers,
        check_run_scorers,
        reference_images,
        score_run_dir,
        unavailable_metrics,
    )
    from argus_proof.models import ProofError, RunScorerName
    from argus_proof.reports import ReportStore

    categories = get_args(TargetCategory)
    if target_category not in categories:
        typer.echo(f"unknown --target-category {target_category!r} (known: {', '.join(categories)})", err=True)
        raise typer.Exit(2)
    picked = [m.strip() for item in scorers or [] for m in item.split(",") if m.strip()] or None
    try:
        selected = check_run_scorers(picked)
    except ValueError as exc:
        typer.echo(f"--scorers: {exc}", err=True)
        raise typer.Exit(2) from exc

    required = [m.strip() for item in require_scorers or [] for m in item.split(",") if m.strip()]
    known = [sc.provenance().metric for sc in all_reporting_scorers()]
    unknown = [m for m in required if m not in known]
    if unknown:
        typer.echo(
            f"unknown metric(s) for --require-scorers: {', '.join(unknown)} (known: {', '.join(known)})", err=True
        )
        raise typer.Exit(2)
    # --scorers can leave a required metric out. It then never runs, installed or not, so the
    # gate would pass on a report that doesn't contain it. Phash dedup/diversity are not
    # RunScorerName values: they always run, and requiring one of them is not a deselection.
    not_selected = [m for m in required if m in get_args(RunScorerName) and m not in selected]
    if not_selected:
        typer.echo(
            f"required scorer(s) not selected: {', '.join(not_selected)} — include them in --scorers",
            err=True,
        )
        raise typer.Exit(2)
    # A scorer the run didn't pick isn't missing; phash dedup/diversity always run, so theirs always counts.
    missing = [m for m in unavailable_metrics() if m in selected or m not in get_args(RunScorerName)]
    missing_required = [m for m in required if m in missing]
    if missing_required:
        typer.echo(
            f"required scorer(s) unavailable: {', '.join(missing_required)} — install argus-proof[score] "
            "(and set PROOF_NUDENET_URL for safety, PROOF_PUPPET_URL for pose), or use the -score image",
            err=True,
        )
        raise typer.Exit(2)
    # An available scorer still measures nothing when the run's inputs leave it nothing to measure.
    refs = reference_images(references) if references else []
    unmeasurable: list[str] = []
    if "identity" in required and target_category != "identity":
        unmeasurable.append(f"identity (--target-category is {target_category}, ArcFace scores only identity)")
    if not refs:
        why = f"no images under {references}" if references else "no --references"
        unmeasurable += [f"{m} ({why})" for m in ("identity", "likeness") if m in required]
    if unmeasurable:
        typer.echo(f"required scorer(s) cannot measure this run: {', '.join(unmeasurable)}", err=True)
        raise typer.Exit(2)
    if missing:
        typer.echo(
            f"warning: no scorer available for {', '.join(missing)}; those metrics will be empty and their "
            "groups left for review (install argus-proof[score], or use the -score image; safety and pose need "
            "PROOF_NUDENET_URL and PROOF_PUPPET_URL)",
            err=True,
        )

    try:
        rep = score_run_dir(run_dir, references=refs, scorers=picked, target_category=target_category)
    except (EvaluateError, ProofError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc

    if save:
        path = ReportStore(reports_dir).save(rep)
        typer.echo(f"report -> {path}", err=json_out)  # keep stdout clean for --json
    if json_out:
        typer.echo(rep.model_dump_json(indent=2))
    else:
        _echo_report(rep)


@app.command()
def report(
    run_id: str = Argument("", help="Run to show; omit to list every stored report"),
    reports_dir: Path | None = Option(None, "--reports-dir", help="Report store (default $ARGUS_PROOF_REPORTS_DIR)"),
    json_out: bool = Option(False, "--json", help="Print JSON instead of the human digest"),
) -> None:
    """Show a stored EvalReport (or list all of them) with its pass/fail verdict."""
    from argus_proof.models import ProofError
    from argus_proof.reports import ReportStore

    store = ReportStore(reports_dir)
    if not run_id:
        summaries = store.list()
        if json_out:
            import json as _json

            typer.echo(_json.dumps([s.model_dump() for s in summaries], indent=2))
            return
        if not summaries:
            typer.echo(f"no reports in {store.root}")
            return
        for s in summaries:
            status = "PENDING" if s.pending else ("PASSED" if s.passed else "FAILED")
            typer.echo(
                f"{s.run_id}: {status} — pass rate {s.pass_rate:.0%}, {s.n_images} images, {s.n_needs_hitl} need review"
            )
        return

    try:
        rep = store.get(run_id)
    except FileNotFoundError as exc:
        typer.echo(f"no report for run {run_id!r} in {store.root}", err=True)
        raise typer.Exit(2) from exc
    except ProofError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from exc

    if json_out:
        typer.echo(rep.model_dump_json(indent=2))
    else:
        _echo_report(rep)


@app.command()
def gate(
    report_json: Path = Argument(..., help="Scored EvalReport JSON to gate"),
    min_pass_rate: float = Option(0.75, help="Minimum aggregate pass-rate"),
    min_pass_rate_ci_lower: float | None = Option(None, help="Minimum Wilson lower bound on the pass-rate"),
    min_identity: float | None = Option(None, help="Minimum mean identity score (ArcFace, human faces)"),
    min_likeness: float | None = Option(
        None, help="Minimum mean likeness score (DINOv2 vs the references: masked or non-human subjects, scenes)"
    ),
    max_unsafe_rate: float | None = Option(None, help="Maximum fraction of images flagged unsafe"),
    confidence: float = Option(0.95, help="Confidence level for the CI lower bound"),
    min_pose_diversity: float | None = Option(
        None,
        help="Turn on the pose-collapse gate: minimum run-level pose diversity (argus-puppet; suggested 0.3, "
        "calibrated on synthetic poses only). A run whose pose block isn't measurable fails it",
    ),
    max_pose_cluster_share: float | None = Option(
        None,
        help="A largest pose cluster at or above this share is a collapse. Turns the pose gate on by itself too; "
        "with only --min-pose-diversity the ceiling is 0.75",
    ),
    max_leak: float | None = Option(
        None,
        help="Turn on the training-face leak gate: the worst output face's ArcFace cosine to its nearest training "
        "face must be under this (not calibrated yet; 0.4 is where buffalo_l starts reading one person). A run "
        "whose training set wasn't compared fails it",
    ),
) -> None:
    """Gate a scored EvalReport against acceptance thresholds; exit non-zero if rejected (for CI)."""
    from argus_proof.acceptance import evaluate_acceptance
    from argus_proof.models import AcceptanceThresholds

    report = _load_report(report_json)

    try:
        thresholds = AcceptanceThresholds(
            min_pass_rate=min_pass_rate,
            min_pass_rate_ci_lower=min_pass_rate_ci_lower,
            min_identity_mean=min_identity,
            min_likeness_mean=min_likeness,
            max_unsafe_rate=max_unsafe_rate,
            confidence=confidence,
            min_pose_diversity=min_pose_diversity,
            max_pose_cluster_share=max_pose_cluster_share,
            max_leak=max_leak,
        )
    except ValueError as exc:  # out-of-range option (e.g. --confidence 1.0)
        typer.echo(f"invalid threshold: {exc}", err=True)
        raise typer.Exit(2) from exc

    result = evaluate_acceptance(report, thresholds)
    for check in result.checks:
        # A passing check that carries a code is a flag for review (pose_copying), never a reject.
        mark = ("FLAG" if check.code else "PASS") if check.passed else "FAIL"
        code = f" ({check.code})" if check.code else ""
        typer.echo(f"[{mark}] {check.name}{code}: {check.detail}")
    typer.echo("ACCEPTED" if result.passed else "REJECTED")
    raise typer.Exit(0 if result.passed else 1)


@app.command()
def recommend(
    report_json: Path = Argument(..., help="Scored EvalReport JSON to analyse"),
    store: Path | None = Option(
        None, "--store", help="CrossRunStore parquet: also recommend the best checkpoint / LoRA weight (needs [stats])"
    ),
    min_pose_diversity: float | None = Option(
        None, help="Route a pose collapse below this diversity (off by default, like the gate's)"
    ),
    max_pose_cluster_share: float = Option(0.75, help="With --min-pose-diversity: the largest pose cluster's ceiling"),
    max_leak: float | None = Option(
        None, help="Route outputs whose face is at or over this ArcFace cosine to a training face (off by default)"
    ),
) -> None:
    """Suggest routed fixes (which suite stage to act on) from a scored EvalReport."""
    from argus_proof.recommend import RecommendConfig
    from argus_proof.recommend import recommend as _recommend

    try:
        config = RecommendConfig(
            min_pose_diversity=min_pose_diversity, max_pose_cluster_share=max_pose_cluster_share, max_leak=max_leak
        )
    except ValueError as exc:
        typer.echo(f"invalid threshold: {exc}", err=True)
        raise typer.Exit(2) from exc

    report = _load_report(report_json)

    cross_run = None
    if store is not None:
        try:
            import polars  # noqa: F401  (the store needs the [stats] extra)
        except ImportError as exc:
            typer.echo("--store needs the stats extra: pip install 'argus-proof[stats]'", err=True)
            raise typer.Exit(2) from exc
        from argus_proof.crossrun import CrossRunStore

        cross_run = CrossRunStore(store)

    recommendations = _recommend(report, config=config, store=cross_run)
    if not recommendations:
        typer.echo("no recommendations — nothing actionable")
        return
    for rec in recommendations:
        typer.echo(_format_recommendation(rec))


def _format_recommendation(rec) -> str:  # noqa: ANN001 - Recommendation, avoids an import at module load
    """One line per recommendation, surfacing the numeric evidence when present."""
    detail = ""
    if rec.metric is not None and rec.value is not None:
        threshold = f" vs {rec.threshold:.2f}" if rec.threshold is not None else ""
        detail = f" [{rec.metric} {rec.value:.2f}{threshold}]"
    return f"[{rec.stage}] {rec.issue}{detail}: {rec.action}"


@app.command()
def experiment(
    matrix_json: Path = Argument(..., help="ExperimentMatrix JSON (factors × levels)"),
    export_dir: Path = Option(..., "--export", help="Curator export dir to source base prompts from"),
    max_gpu_hours: float | None = Option(None, help="Refuse to expand if the matrix exceeds this GPU-hour budget"),
) -> None:
    """Expand an A/B experiment matrix and report the up-front per-cell cost estimate."""
    from argus_proof.experiment import ExperimentError, ExperimentMatrix, expand_experiment
    from argus_proof.grid import GridError, read_export_prompts

    matrix = _load_model(matrix_json, ExperimentMatrix, "ExperimentMatrix")

    try:
        prompts = read_export_prompts(export_dir)
        plan = expand_experiment(matrix, prompts, max_gpu_hours=max_gpu_hours)
    except (ExperimentError, GridError) as exc:
        typer.echo(f"cannot expand experiment: {exc}", err=True)
        raise typer.Exit(1) from exc

    est = plan.estimate
    typer.echo(f"experiment {plan.run_id_prefix}: {est.n_cells} cells, {est.n_runs} runs, {est.n_images} images")
    for cell in plan.cells:
        typer.echo(f"  [{cell.cell_id}] {cell.plan.estimate.n_images} images ({cell.plan.estimate.n_runs} runs)")
    typer.echo(f"est. {est.est_gpu_hours:.1f} GPU-hours @ {est.seconds_per_image:g}s/image")


@app.command()
def explore(
    report_json: Path = Argument(..., help="Scored EvalReport JSON to open in FiftyOne"),
    images: Path = Option(..., "--images", help="Dir of generated images named <image_id>.<ext>"),
    name: str | None = Option(None, "--name", help="FiftyOne dataset name (default: auto)"),
    umap: bool = Option(False, "--umap", help="Compute a UMAP embedding visualisation (needs umap-learn)"),
    launch: bool = Option(True, "--launch/--no-launch", help="Open the FiftyOne App (blocks until closed)"),
    ingest: Path | None = Option(
        None, "--ingest", help="After the App closes, fold rating:/reject: tags back and write the report here"
    ),
    rater: str | None = Option(None, "--rater", help="Rater id stamped on ingested tags"),
    overwrite: bool = Option(
        False, "--overwrite", help="Replace an existing FiftyOne dataset of the same --name (its tags are lost)"
    ),
    resume: bool = Option(
        False,
        "--resume",
        help="Reopen the existing dataset --name with its tags instead of rebuilding it (e.g. to retry --ingest)",
    ),
) -> None:
    """Open a scored run in FiftyOne with metrics attached, for embedding viz + tag triage."""
    from argus_proof import explore as fo_explore
    from argus_proof.models import ProofError

    if not fo_explore.is_available():
        typer.echo("explore needs the fiftyone extra: pip install 'argus-proof[fiftyone]'", err=True)
        raise typer.Exit(2)
    if resume and (name is None or overwrite):
        typer.echo("--resume needs --name and can't be combined with --overwrite", err=True)
        raise typer.Exit(2)

    report = _load_report(report_json)
    dataset = None
    try:
        if resume:
            if not fo_explore.dataset_exists(name):
                typer.echo(f"no FiftyOne dataset named {name!r} to resume", err=True)
                raise typer.Exit(2)
            dataset = fo_explore.load_dataset(name)
            typer.echo(f"dataset {dataset.name!r}: {len(dataset)} samples (resumed, tags kept)")
        else:
            if name is not None and not overwrite and fo_explore.dataset_exists(name):
                # FiftyOne datasets share one database and hold the App's triage tags:
                # never delete one just because a name was reused.
                typer.echo(
                    f"a FiftyOne dataset named {name!r} already exists; pass --resume to reopen it with its tags,"
                    " or --overwrite to replace it",
                    err=True,
                )
                raise typer.Exit(2)
            paths = fo_explore.image_paths_from_dir(images)
            dataset = fo_explore.to_fiftyone_dataset(report, paths, name=name, overwrite=overwrite)
            typer.echo(f"dataset {dataset.name!r}: {len(dataset)} samples ({len(paths)} images found)")

        if umap:
            fo_explore.compute_visualization(dataset)
            typer.echo("computed UMAP visualisation (brain_key='proof_viz')")
    except (OSError, ProofError) as exc:
        typer.echo(f"explore failed: {exc}", err=True)
        raise typer.Exit(2) from exc

    def keep_for_retry(why: str) -> None:
        # The App's tags exist only in the dataset now. A non-persistent one is
        # deleted when FiftyOne's database shuts down, and rebuilding it (a re-run
        # with --overwrite, or without --name) starts from the report's tags, so
        # keep it and say how to fold the tags back in.
        dataset.persistent = True
        # Quoted, so the line pastes as-is when a path or the dataset name has a space or a shell character.
        retry = ["argus-proof", "explore", str(report_json), "--images", str(images), "--name", dataset.name]
        retry += ["--resume", "--no-launch", "--ingest", str(ingest)] + (["--rater", rater] if rater else [])
        typer.echo(
            f"{why}\nThe App's tags are kept in FiftyOne dataset {dataset.name!r}. Retry with:\n"
            f"  {shlex.join(retry)}\nDon't pass --overwrite: it replaces the dataset and its tags are lost.",
            err=True,
        )

    if launch:
        try:
            fo_explore.launch_app(dataset).wait()  # block until the App is closed
        except KeyboardInterrupt:
            # Ctrl-C is how a blocking FiftyOne session is usually stopped: it ends the
            # triage, so fold the tags back in as closing the App would.
            if ingest is None:
                raise
            typer.echo("App wait interrupted: ingesting the tags made so far", err=True)
        except (OSError, ProofError) as exc:
            if ingest is not None:
                keep_for_retry(f"explore failed: {exc}")
            else:
                typer.echo(f"explore failed: {exc}", err=True)
            raise typer.Exit(2) from exc
        except BaseException as exc:
            if ingest is not None:
                keep_for_retry(f"explore failed: {exc!r}")
            raise

    if ingest is not None:
        try:
            updated = fo_explore.ingest_from_dataset(dataset, report, rater=rater)
            _write_atomic(ingest, updated.model_dump_json(indent=2) + "\n")
        except (OSError, ProofError) as exc:
            keep_for_retry(f"ingest failed: {exc}")
            raise typer.Exit(2) from exc
        except BaseException as exc:  # a second Ctrl-C, or any other error, must not lose the tags either
            keep_for_retry(f"ingest failed: {exc!r}")
            raise
        typer.echo(f"ingested tags -> {ingest} (verdict: {'pass' if updated.verdict.passed else 'fail'})")


def _write_atomic(path: Path, text: str) -> None:
    """Write *text* to *path* through a temp file in the same directory, so a failed write leaves the old file whole."""
    import os
    import tempfile

    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


DEFAULT_SCHEMA_PATH = Path("schema/proof-wire.schema.json")


@app.command()
def schema(
    output: Path = Option(DEFAULT_SCHEMA_PATH, "--output", "-o", help="Where to write the JSON Schema"),
    check: bool = Option(False, "--check", help="Exit non-zero if the committed schema is stale (for CI)"),
) -> None:
    """Emit the wire-contract JSON Schema consumers codegen against."""
    # It writes --output itself; never redirect stdout into the schema file, which would append the status line.
    from argus_cortex.wire import sync_schema

    from argus_proof.models import render_wire_schema

    result = sync_schema(render_wire_schema(), output, check=check, command="argus-proof schema")
    typer.echo(result.message, err=not result.ok)
    if not result.ok:
        raise typer.Exit(1)


@app.command()
def serve(
    port: int = Option(8104, "--port", "-p", help="Port to listen on"),
    host: str = Option(
        "127.0.0.1",
        "--host",
        help=(
            "Host to bind to. Loopback by default, so the studio frontend reaches it locally; pass an address to "
            "listen wider. Off loopback every write route needs $ARGUS_PROOF_API_TOKEN (503 until it is set)."
        ),
    ),
    cors: bool = Option(False, "--cors", help="Enable CORS for the localhost studio frontend (:3000)"),
    cors_origin: list[str] = Option(
        [], "--cors-origin", help="Allowed CORS origin (repeatable; implies CORS; or PROOF_CORS_ORIGINS)"
    ),
    cors_any: bool = Option(
        False, "--cors-any", help="Allow ANY origin to read, credential-less (public demos only; implies CORS)"
    ),
    read_only: bool | None = Option(
        None,
        "--read-only/--no-read-only",
        help="Replay/demo mode: serve stored reports but 403 all live eval + writes (default: $ARGUS_PROOF_READ_ONLY).",
    ),
    devmode: bool | None = Option(
        None,
        "--devmode/--no-devmode",
        help="Register the /purge routes that delete runs and their reports (default: $ARGUS_PROOF_DEVMODE).",
    ),
    graceful_timeout: int = Option(
        5,
        "--graceful-timeout",
        min=0,
        envvar="ARGUS_PROOF_GRACEFUL_TIMEOUT",
        help="Seconds a stop waits for open responses (a /run/stream watcher) before closing them and running the"
        " shutdown, which then waits up to 300 s for runs still going. The container's stop grace must exceed both.",
    ),
) -> None:
    """Start the argus-proof micro-server (FastAPI) on :8104."""
    try:
        import uvicorn
    except ImportError as _exc:  # pragma: no cover
        typer.echo("Server requires: pip install argus-proof[server]", err=True)
        raise typer.Exit(1) from _exc

    from argus_cortex.server import api_token_required, is_loopback_host

    from argus_proof.server import create_app
    from argus_proof.server.app import API_TOKEN_ENV

    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.INFO))
    # Without the token, the write routes stay open only on a server nothing off this machine can reach by its bind
    # address (cortex ADR-0012, docs/adr/0019).
    loopback = is_loopback_host(host)
    if not loopback and not api_token_required(API_TOKEN_ENV, open_without_token=True):
        typer.echo(
            f"Warning: binding {host} with {API_TOKEN_ENV} unset: every write route (run, score, report writes, "
            "review, purge) answers 503 until it is set. Callers send it as Authorization: Bearer.",
            err=True,
        )
    application = create_app(
        cors=cors,
        cors_origins=cors_origin or None,
        cors_allow_any=cors_any,
        read_only=read_only,
        devmode=devmode,
        open_without_token=loopback,
    )
    # Bounded: uvicorn otherwise waits without limit for open responses before the lifespan shutdown, and a
    # /run/stream response stays open for its whole run, so an orchestrator's stop grace kills the process first.
    uvicorn.run(application, host=host, port=port, timeout_graceful_shutdown=graceful_timeout)


if __name__ == "__main__":
    app()
