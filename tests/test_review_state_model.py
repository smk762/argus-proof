"""Model-based test of a run's review state (#233): hypothesis runs random sequences of reviews
(``ReportStore.review`` → ``apply_hitl``), refinements (``ReportStore.refine`` → ``apply_refinement``) and
archive passes (``archive_run``) against a small model of what each should do, and checks the stored report
and the run directory against the model after every step.

Example tests cover the known paths one by one; this checks that no order of them breaks the rules:
- the stored aggregate and verdict always equal ``summarise(rows)`` under the report's own gate
- a refinement sits only on a passing image, and a refused refinement batch changes nothing
- after an archive pass the passing-images zip holds exactly the passing images whose file still exists, each
  with its own bytes, and every pending image is back on disk
- a blank-slate pass leaves no loose file for a decided image, and nothing else removes a file

One limit is by design (ADR 0006): a blank-slate pass deletes a rejected image's file and keeps only its
metadata, so an image rejected, archived and then passed on a later review has no file left to zip. The model
tracks that ("gone") instead of expecting the zip to hold it.
"""

from __future__ import annotations

import shutil
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import (
    RuleBasedStateMachine,
    initialize,
    invariant,
    precondition,
    rule,
    run_state_machine_as_test,
)

from argus_proof.archive import PASSING_ZIP_NAME, REJECT_ARCHIVE_NAME, REPORT_NAME, archive_run
from argus_proof.models import (
    EvalReport,
    GateConfig,
    GeneratedImage,
    ImageScores,
    MetricScores,
    ModelRef,
    Refinement,
    RejectArchive,
    RejectReason,
    RunManifest,
    SamplingParams,
)
from argus_proof.refinement import RefinementError, RefinementImageUpdate, RefinementRequest
from argus_proof.reports import HitlImageUpdate, HitlRequest, ReportStore
from argus_proof.scoring.gate import gate_image
from argus_proof.scoring.summary import summarise

RUN = "run.v2"
# (image_id, file under the run directory, near-duplicate group). Ids hold the run id's dot; two files have no
# suffix and one sits in a sub-directory, so the zip's entry names are told apart by more than a basename.
IMAGES = (
    ("run.v2-1", "run.v2-1.png", None),
    ("run.v2-2", "second", 0),
    ("a.b", "third", 0),
    ("plain-4", "plain-4.png", None),
    ("run.v2-5", "nested/run.v2-5.webp", 1),
)
IDS = [image_id for image_id, _, _ in IMAGES]
ARCNAME = {image_id: f"{image_id}{Path(rel).suffix}" for image_id, rel, _ in IMAGES}
assert len(set(ARCNAME.values())) == len(IMAGES)

unit = st.floats(min_value=0.0, max_value=1.0)
image_ids = st.sampled_from(IDS)
raters = st.one_of(st.none(), st.sampled_from(["ann", "bob"]))
reasons = st.lists(st.builds(RejectReason, code=st.sampled_from(["anatomy", "unsafe", "other"])), max_size=2)
# The widest band a config allows: it decides only a composite of exactly 0.0 or 1.0.
UNDECIDED = GateConfig(auto_pass=1.0, auto_fail=0.0, run_pass_rate=0.0)
gates = st.sampled_from(
    [
        GateConfig(),
        GateConfig(auto_pass=0.5, auto_fail=0.5, run_pass_rate=0.5),
        GateConfig(hard_gates={"identity": 0.6}, run_pass_rate=1.0),
        UNDECIDED,
    ]
)
metrics = st.builds(
    MetricScores,
    identity=st.none() | unit,
    clip_score=st.none() | unit,
    aesthetic=st.none() | unit,
    safety=st.none() | unit,
)


def _bytes(image_id: str) -> bytes:
    return f"pixels of {image_id}".encode()


def _manifest() -> RunManifest:
    return RunManifest(
        run_id=RUN,
        base_checkpoint=ModelRef(name="base.safetensors", sha256="a" * 64),
        sampling=SamplingParams(sampler="euler", scheduler="normal", steps=20, cfg=6.0, width=64, height=64),
        prompt="a photo of sks",
        seeds=list(range(len(IMAGES))),
        engine="comfyui",
        engine_version="0.3.0",
    )


@dataclass
class Row:
    """What the model expects of one image: its review state, and where its bytes are."""

    metrics: MetricScores
    passed: bool | None
    rating: int | None = None
    rater: str | None = None
    reasons: list[RejectReason] = field(default_factory=list)
    refinement: Refinement | None = None
    loose: bool = True  # a file at the image's path
    zipped: bool = False  # an entry in the passing-images zip


class ReviewState(RuleBasedStateMachine):
    def __init__(self) -> None:
        super().__init__()
        self.base = Path(tempfile.mkdtemp(prefix="review-model-"))
        self.run_dir = self.base / "runs" / RUN
        self.store = ReportStore(self.base / "reports")
        self.rows: dict[str, Row] = {}
        self.gate = GateConfig()
        self.images: list[GeneratedImage] = []

    def teardown(self) -> None:
        shutil.rmtree(self.base, ignore_errors=True)

    @initialize(gate=st.one_of(st.none(), gates), scored=st.lists(metrics, min_size=len(IMAGES), max_size=len(IMAGES)))
    def score_the_run(self, gate: GateConfig | None, scored: list[MetricScores]) -> None:
        """A freshly scored run: every verdict is the gate's, every image file is on disk."""
        self.gate = gate or GateConfig()  # a report stored without a gate was scored with the defaults
        rows = []
        for seed, ((image_id, rel, group), image_metrics) in enumerate(zip(IMAGES, scored, strict=True)):
            path = self.run_dir / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(_bytes(image_id))
            self.images.append(
                GeneratedImage(image_id=image_id, run_id=RUN, seed=seed, path=str(path), width=1, height=1)
            )
            passed, why = gate_image(image_metrics, self.gate)
            rows.append(
                ImageScores(
                    image_id=image_id,
                    seed=seed,
                    metrics=image_metrics,
                    passed=passed,
                    reject_reasons=why,
                    duplicate_group=group,
                )
            )
            self.rows[image_id] = Row(metrics=image_metrics, passed=passed, reasons=why)
        aggregate, verdict = summarise(rows, gate=self.gate, diversity=0.5)
        self.store.save(EvalReport(run_id=RUN, images=rows, aggregate=aggregate, verdict=verdict, gate=gate))

    # ── rules ────────────────────────────────────────────────────────────────

    @rule(
        rater=raters,
        gate=st.one_of(st.none(), gates),
        updates=st.lists(
            st.tuples(image_ids | st.just("not-in-the-run"), st.none() | st.integers(1, 5), reasons), max_size=4
        ),
    )
    def review(self, rater: str | None, gate: GateConfig | None, updates: list[tuple]) -> None:
        request = HitlRequest(
            rater=rater,
            gate=gate,
            updates=[HitlImageUpdate(image_id=i, hitl_rating=r, reject_reasons=why) for i, r, why in updates],
        )
        self.store.review(RUN, request)
        for image_id, rating, why in {u[0]: u for u in updates}.values():  # the last update to an image wins
            row = self.rows.get(image_id)
            if row is None:
                continue
            if why:
                row.passed = False
            elif rating is not None:
                row.passed = rating >= 3
            else:  # retracted: the gate decides again, under the batch's gate when it names one
                row.passed = gate_image(row.metrics, gate or self.gate)[0]
            row.rating, row.reasons = rating, why
            row.rater = rater if rater is not None else row.rater
            if row.passed is not True:
                row.refinement = None

    @rule(image_id=image_ids, rating=st.integers(3, 5), rater=raters)
    def approve(self, image_id: str, rating: int, rater: str | None) -> None:
        """One image passed by a reviewer: the step that puts it in the next zip."""
        self.review(rater=rater, gate=None, updates=[(image_id, rating, [])])

    @rule(image_id=image_ids)
    def send_back_for_review(self, image_id: str) -> None:
        """One image's verdict retracted under a gate that decides nothing: it is pending again, wherever its
        file was (loose, zipped by an earlier archive pass, or deleted as a reject)."""
        self.review(rater=None, gate=UNDECIDED, updates=[(image_id, None, [])])

    @rule(
        rater=raters,
        updates=st.lists(
            st.tuples(
                image_ids | st.just("not-in-the-run"),
                st.none() | st.integers(1, 5),
                st.none() | st.sampled_from(["", "sharp"]),
            ),
            max_size=3,
        ),
    )
    def refine(self, rater: str | None, updates: list[tuple]) -> None:
        request = RefinementRequest(
            rater=rater,
            updates=[RefinementImageUpdate(image_id=i, rank=rank, notes=notes) for i, rank, notes in updates],
        )
        if any(i not in self.rows or self.rows[i].passed is not True for i, _, _ in updates):
            with pytest.raises(RefinementError):
                self.store.refine(RUN, request)
            return  # refused whole: the invariants check nothing moved
        self.store.refine(RUN, request)
        for image_id, rank, notes in {u[0]: u for u in updates}.values():
            row = self.rows[image_id]
            prior = row.refinement
            if rank is None:
                row.refinement = None
                continue
            row.refinement = Refinement(
                rank=rank,
                notes=notes if notes is not None else (prior.notes if prior else None),
                rater=rater if rater is not None else (prior.rater if prior else None),
            )

    @rule(blank_slate=st.booleans(), rater=raters)
    def archive(self, blank_slate: bool, rater: str | None) -> None:
        report = self.store.get(RUN)
        result = archive_run(self.run_dir, self.images, report, _manifest(), rater_id=rater, blank_slate=blank_slate)

        for row in self.rows.values():
            has_file = row.loose or row.zipped
            if row.passed is None and row.zipped:
                row.loose = True  # sent back for review: restored from the zip
            row.zipped = row.passed is True and has_file
            if blank_slate and row.passed is not None:
                row.loose = False  # archived (zipped, or recorded as a reject), so its loose file goes

        passing = {i for i, row in self.rows.items() if row.zipped}
        assert self._zip_names() == {ARCNAME[i] for i in passing}
        # Exactly the images that pass now, short only of those whose file an earlier pass deleted as rejected.
        for image_id, row in self.rows.items():
            if row.passed is True and not row.zipped:
                assert not row.loose and not self._path(image_id).exists()
            if row.passed is None and (row.loose or row.zipped):
                assert self._path(image_id).read_bytes() == _bytes(image_id)  # pending: on disk for review
        assert result.n_passing == len(passing)
        assert result.n_rejected == sum(1 for row in self.rows.values() if row.passed is False)
        assert result.n_pending == sum(1 for row in self.rows.values() if row.passed is None)
        assert (result.passing_zip is None) == (not passing)
        assert EvalReport.model_validate_json((self.run_dir / REPORT_NAME).read_text(encoding="utf-8")) == report
        rejects = RejectArchive.model_validate_json((self.run_dir / REJECT_ARCHIVE_NAME).read_text(encoding="utf-8"))
        assert sorted(r.seed for r in rejects.records) == sorted(
            IDS.index(i) for i, row in self.rows.items() if row.passed is False
        )
        assert all(r.rater_id == rater and r.run_id == RUN for r in rejects.records)

    @precondition(lambda self: self.rows)
    @rule(run_id=st.sampled_from(["other-run", "run.v2-1"]))
    def review_of_a_run_with_no_report_is_refused(self, run_id: str) -> None:
        with pytest.raises(FileNotFoundError):
            self.store.review(run_id, HitlRequest())
        assert self.store.run_ids() == [RUN]

    # ── invariants ───────────────────────────────────────────────────────────

    def _path(self, image_id: str) -> Path:
        return next(Path(img.path) for img in self.images if img.image_id == image_id)

    def _zip_names(self) -> set[str]:
        zip_path = self.run_dir / PASSING_ZIP_NAME
        if not zip_path.is_file():
            return set()
        with zipfile.ZipFile(zip_path) as zf:
            names = zf.namelist()
            assert names and len(names) == len(set(names))  # no empty zip is kept, and no entry twice
            by_arcname = {arcname: image_id for image_id, arcname in ARCNAME.items()}
            for name in names:
                assert zf.read(name) == _bytes(by_arcname[name])
        return set(names)

    @invariant()
    def the_stored_report_matches_the_model(self) -> None:
        if not self.rows:
            return
        report = self.store.get(RUN)
        assert [img.image_id for img in report.images] == IDS
        for img in report.images:
            row = self.rows[img.image_id]
            got = (img.passed, img.hitl_rating, img.hitl_rater, img.reject_reasons, img.refinement, img.metrics)
            assert got == (row.passed, row.rating, row.rater, row.reasons, row.refinement, row.metrics), img.image_id

    @invariant()
    def a_refinement_sits_only_on_a_passing_image(self) -> None:
        if self.rows:
            assert all(img.passed is True for img in self.store.get(RUN).images if img.refinement is not None)

    @invariant()
    def the_stored_aggregate_and_verdict_are_the_roll_up_of_the_rows(self) -> None:
        if not self.rows:
            return
        report = self.store.get(RUN)
        assert report.gate in (None, self.gate)  # a batch's own gate is never stored
        aggregate, verdict = summarise(report.images, gate=self.gate, diversity=0.5, n_images=len(IMAGES))
        assert report.aggregate == aggregate
        assert report.verdict == verdict
        assert not (verdict.passed and verdict.pending)
        assert aggregate.n_passed + aggregate.n_needs_hitl <= aggregate.n_groups
        (summary,) = self.store.list()
        assert (summary.passed, summary.pending, summary.pass_rate) == (
            verdict.passed,
            verdict.pending,
            aggregate.pass_rate,
        )
        assert summary.n_refined == sum(1 for row in self.rows.values() if row.refinement is not None)

    @invariant()
    def the_files_are_where_the_model_says(self) -> None:
        """Only an archive pass moves a file: a review or a refinement leaves the zip and the run directory alone."""
        for image_id, row in self.rows.items():
            path = self._path(image_id)
            assert path.is_file() == row.loose, image_id
            if row.loose:
                assert path.read_bytes() == _bytes(image_id)
        if self.rows:
            assert self._zip_names() == {ARCNAME[i] for i, row in self.rows.items() if row.zipped}


def test_no_sequence_of_reviews_refinements_and_archive_passes_breaks_the_review_state() -> None:
    # The profile's example count scaled down (each example is a sequence of steps on disk): 60 by default,
    # 600 under HYPOTHESIS_PROFILE=deep.
    examples = max(60, settings().max_examples // 5)
    run_state_machine_as_test(
        ReviewState, settings=settings(max_examples=examples, stateful_step_count=25, deadline=None)
    )
