"""Persistence + human-in-the-loop review for :class:`EvalReport`s.

Where a report lives between "scored" and "reviewed": a flat directory of
``<run_id>.json`` files, a compact summary listing for the /proof run browser,
and the apply-HITL flow that folds a reviewer's 5-star ratings and structured
reject reasons back into a report — then recomputes its group-collapsed pass-rate
and verdict through the same :func:`~argus_proof.scoring.summary.summarise` the
automated pass uses, so a human decision and an auto decision roll up identically.

The store is deliberately a directory of JSON files, not a database: a proof run
already owns a directory, reports are write-once-then-annotate, and a plain file
is trivially inspectable and portable (the CLI ``gate`` verb reads the same JSON).
"""

from __future__ import annotations

import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

try:  # POSIX file locking for read-modify-write updates (issue #34).
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX dev machines lose locking, nothing else
    fcntl = None  # type: ignore[assignment]

from argus_cortex.fs import PathRefused, safe_join
from pydantic import BaseModel, Field

from argus_proof.declared import (
    REPORTS_DIR,
)
from argus_proof.models import EvalReport, GateConfig, ProofError, RejectReason, ReportSummary
from argus_proof.scoring.gate import gate_image
from argus_proof.scoring.summary import summarise

if TYPE_CHECKING:
    from argus_proof.refinement import RefinementRequest

# Where reports live when the server/CLI isn't told otherwise. Override per
# deployment (compose mounts a volume here) with ARGUS_PROOF_REPORTS_DIR.
ENV_REPORTS_DIR = REPORTS_DIR.name
DEFAULT_REPORTS_DIR = "reports"


class HitlImageUpdate(BaseModel):
    """A reviewer's verdict on one image: a star rating and/or reject reasons.

    Addressed by ``image_id`` (the report's opaque handle). An update *fully
    specifies* the reviewer's decision for that image: ``hitl_rating`` and
    ``reject_reasons`` replace whatever the image had, so send the existing
    values to keep them and send ``null`` / ``[]`` to clear them (letting a
    reviewer retract a rating). A non-empty ``reject_reasons`` marks the image
    rejected regardless of stars.
    """

    image_id: str
    hitl_rating: int | None = Field(default=None, ge=1, le=5)
    reject_reasons: list[RejectReason] = Field(default_factory=list)


class HitlRequest(BaseModel):
    """A batch of HITL updates from one rater against a run's images.

    ``rater`` is stamped onto every image the batch touches (for later
    inter-rater reliability). ``gate`` re-judges this batch's images under other
    thresholds when no human verdict decides them; the run's aggregate and verdict
    stay under the gate the run was scored with (``EvalReport.gate``, or the
    defaults for a report that predates it), which is also the default for the batch.
    """

    rater: str | None = None
    gate: GateConfig | None = None
    updates: list[HitlImageUpdate] = Field(default_factory=list)


def reports_root(root: str | os.PathLike[str] | None = None) -> Path:
    """The reports directory: explicit *root* > ``$ARGUS_PROOF_REPORTS_DIR`` > default."""
    return Path(root or REPORTS_DIR.get() or DEFAULT_REPORTS_DIR)


def summarise_report(report: EvalReport) -> ReportSummary:
    """Compress a full report down to its list-view digest."""
    agg = report.aggregate
    return ReportSummary(
        run_id=report.run_id,
        passed=report.verdict.passed,
        pending=report.verdict.pending,
        pass_rate=agg.pass_rate,
        n_images=agg.n_images,
        n_groups=agg.n_groups,
        n_needs_hitl=agg.n_needs_hitl,
        n_refined=sum(1 for img in report.images if img.refinement is not None),
        created_at=report.created_at,
    )


def _hitl_decision(rating: int | None, reject_reasons: list[RejectReason]) -> bool | None:
    """A human's pass/fail from their rating + reasons; ``None`` = still undecided.

    Any reject reason fails the image outright. Otherwise a rating of 3+ passes
    (borderline-but-acceptable) and 1–2 fails; no rating leaves it undecided.
    """
    if reject_reasons:
        return False
    if rating is None:
        return None
    return rating >= 3


def apply_hitl(report: EvalReport, request: HitlRequest) -> EvalReport:
    """Fold *request*'s reviewer decisions into a **copy** of *report*.

    Each touched image gets the rating, reasons, and rater recorded, and its
    ``passed`` flag set from the human decision (a rated/rejected image is no
    longer "needs review"). An update fully specifies the reviewer's decision:
    its ``hitl_rating`` and ``reject_reasons`` replace the image's values, so a
    reviewer can *retract* a rating (send ``null`` / ``[]``) — a cleared image
    with no human verdict falls back to the gate's auto ``passed``, recomputed
    from its metrics (``row.passed`` may hold an earlier human verdict). The
    aggregate and verdict are then recomputed over the updated rows, so the run's
    pass-rate and pending/passed status reflect the review. Untouched images (not
    in the batch) are carried through unchanged.

    A ``request.gate`` applies to this batch's images only (their auto fallback)
    and is neither saved as the report's gate nor used for the run's aggregate and
    verdict: the untouched images were judged under the report's own gate, and the
    stored verdict must be the one re-summarising under the stored gate gives.
    """
    stored_gate = report.gate or GateConfig()  # the default a pre-1.7 report was scored with
    gate = request.gate or stored_gate
    by_id = {u.image_id: u for u in request.updates}
    rows = list(report.images)
    for i, row in enumerate(rows):
        upd = by_id.get(row.image_id)
        if upd is None:
            continue
        # Authoritative: the update's values are the reviewer's final decision
        # for this image (the client sends the full intended state), so they
        # replace the row's — otherwise a cleared rating/reason can't be honored.
        decision = _hitl_decision(upd.hitl_rating, upd.reject_reasons)
        new_passed = decision if decision is not None else gate_image(row.metrics, gate)[0]
        update = {
            "hitl_rating": upd.hitl_rating,
            "hitl_rater": request.rater if request.rater is not None else row.hitl_rater,
            "reject_reasons": upd.reject_reasons,
            "passed": new_passed,
        }
        # A re-review that downgrades the image out of "passing" drops any
        # second-pass refinement, so the layer never orphans onto a failing image.
        if new_passed is not True and row.refinement is not None:
            update["refinement"] = None
        rows[i] = row.model_copy(update=update)
    aggregate, verdict = summarise(
        rows, gate=stored_gate, diversity=report.aggregate.diversity, n_images=report.aggregate.n_images
    )
    return report.model_copy(update={"images": rows, "aggregate": aggregate, "verdict": verdict, "gate": stored_gate})


class ReportStore:
    """A directory of ``<run_id>.json`` :class:`EvalReport`s."""

    def __init__(self, root: str | os.PathLike[str] | None = None) -> None:
        self.root = reports_root(root)

    def _path(self, run_id: str) -> Path:
        # run_id becomes a filename — reject anything that could escape the dir.
        if not run_id or run_id in {".", ".."} or "/" in run_id or "\\" in run_id or "\x00" in run_id:
            raise ProofError(f"invalid run_id {run_id!r}")
        return self.root / f"{run_id}.json"

    def list(self) -> list[ReportSummary]:
        """Every readable report's summary, newest run_id first isn't meaningful —
        sorted by run_id for a stable order. Unreadable/foreign files are skipped
        rather than failing the whole listing."""
        if not self.root.is_dir():
            return []
        summaries: list[ReportSummary] = []
        for path in sorted(self.root.glob("*.json")):
            try:
                report = EvalReport.model_validate_json(path.read_text(encoding="utf-8"))
            except (OSError, ValueError, ProofError):
                continue
            summaries.append(summarise_report(report))
        return summaries

    def has(self, run_id: str) -> bool:
        """Whether a report is stored for *run_id* (readable or not)."""
        return self._path(run_id).is_file()

    def get(self, run_id: str) -> EvalReport:
        """Load one report; raise :class:`FileNotFoundError` if it isn't stored."""
        path = self._path(run_id)
        if not path.is_file():
            raise FileNotFoundError(run_id)
        return EvalReport.model_validate_json(path.read_text(encoding="utf-8"))

    def save(self, report: EvalReport) -> Path:
        """Write (or overwrite) a report, keyed by its ``run_id``.

        Atomic: the JSON is written to a unique temp file and ``os.replace``d over
        the target, so a crash (or a concurrent reader) never sees a torn report.
        Takes the run's update lock, so a whole-report write can't land inside a
        review's or refinement's read-apply-write and be lost to it.
        """
        with self._update_lock(report.run_id):
            return self._save_unlocked(report)

    def _save_unlocked(self, report: EvalReport) -> Path:
        """:meth:`save` for a caller already holding the run's update lock
        (``flock`` is per open file, so taking it again would deadlock)."""
        self.root.mkdir(parents=True, exist_ok=True)
        path = self._path(report.run_id)
        fd, tmp_name = tempfile.mkstemp(dir=self.root, prefix=f".{path.name}.", suffix=".tmp")
        tmp = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(report.model_dump_json(indent=2) + "\n")
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)  # no-op after a successful replace; cleans a partial write
        return path

    @contextmanager
    def _update_lock(self, run_id: str):
        """Serialise read-modify-write updates to one run's report (issue #34).

        ``save`` alone is atomic (temp file + ``os.replace``) but a concurrent
        pair of review/refine calls would each read the same base report and the
        second write would silently drop the first's changes. An exclusive
        ``flock`` on a per-run sidecar lock file makes the whole
        read-apply-write a critical section. On platforms without ``fcntl``
        the lock degrades to a no-op (single-user dev convenience).
        """
        self._path(run_id)  # validate run_id before it becomes a lock filename
        if fcntl is None:  # pragma: no cover - non-POSIX
            yield
            return
        self.root.mkdir(parents=True, exist_ok=True)
        try:
            lock_path = safe_join(self.root, f".{run_id}.lock", label="run_id")
        except PathRefused as exc:
            raise ProofError(f"invalid run_id {run_id!r}") from exc
        with open(lock_path, "w", encoding="utf-8") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    def run_ids(self) -> list[str]:
        """The run ids with a stored report file (sorted), readable or not."""
        if not self.root.is_dir():
            return []
        return sorted(path.stem for path in self.root.glob("*.json") if not path.name.startswith("."))

    def delete(self, run_id: str) -> bool:
        """Remove a run's report; ``True`` if there was one.

        Under the per-run update lock, so a review or refinement already in
        flight finishes first, and one that starts after finds no report rather
        than writing it back. The HITL review and refinement live inside the
        report, so they go with it. The lock sidecar is left in place: unlinking
        a file another process may be waiting to ``flock`` would split the lock.
        A run with no report returns ``False`` before any lock file is created,
        so made-up ids can't fill the directory with sidecars.
        """
        if not self._path(run_id).is_file():
            return False
        with self._update_lock(run_id):
            path = self._path(run_id)
            if not path.is_file():
                return False
            path.unlink()
            return True

    def review(self, run_id: str, request: HitlRequest) -> EvalReport:
        """Apply a HITL batch to a stored report and persist the result."""
        self._require(run_id)
        with self._update_lock(run_id):
            updated = apply_hitl(self.get(run_id), request)
            self._save_unlocked(updated)
        return updated

    def _require(self, run_id: str) -> None:
        """Raise :class:`FileNotFoundError` for a run with no report, before its lock
        file is created (the check inside the lock still catches a racing delete)."""
        if not self._path(run_id).is_file():
            raise FileNotFoundError(run_id)

    def refine(self, run_id: str, request: RefinementRequest) -> EvalReport:
        """Apply a refinement batch (second-pass re-rank) to a stored report and persist it."""
        from argus_proof.refinement import apply_refinement

        self._require(run_id)
        with self._update_lock(run_id):
            updated = apply_refinement(self.get(run_id), request)
            self._save_unlocked(updated)
        return updated
