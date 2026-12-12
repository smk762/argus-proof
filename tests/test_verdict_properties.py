"""Property tests for the verdict roll-up and the review step (#233).

``summarise`` / ``build_verdict`` / ``group_outcomes`` turn per-image rows into a run's aggregate and verdict,
and ``apply_hitl`` folds a reviewer's batch into a report and rolls it up again. The generated rows carry any
mix of verdicts, near-duplicate groups, ratings, reasons and refinements, including ones the gate would never
produce, since a report is also read back from disk.
"""

from __future__ import annotations

import json
import math

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from argus_proof.models import (
    AggregateScores,
    EvalReport,
    GateConfig,
    ImageScores,
    MetricScores,
    Refinement,
    RejectReason,
    Verdict,
)
from argus_proof.reports import HitlImageUpdate, HitlRequest, apply_hitl
from argus_proof.scoring.base import METRIC_FIELDS
from argus_proof.scoring.gate import gate_image
from argus_proof.scoring.summary import build_verdict, group_outcomes, summarise

IDS = [f"run-1-{n}" for n in range(8)]
unit = st.floats(min_value=0.0, max_value=1.0)
verdicts = st.sampled_from([True, False, None])
# A deduper numbers its groups from 0 (summary.group_labels), so generated group ids are not negative.
groups = st.one_of(st.none(), st.integers(0, 3))
reasons = st.lists(
    st.builds(
        RejectReason, code=st.sampled_from(["anatomy", "artifact", "unsafe", "other"]), note=st.none() | st.just("n")
    ),
    max_size=2,
)
ratings = st.one_of(st.none(), st.integers(1, 5))
raters = st.one_of(st.none(), st.sampled_from(["ann", "bob"]))
refinements = st.one_of(
    st.none(), st.builds(Refinement, rank=st.integers(1, 5), notes=st.none() | st.just("n"), rater=raters)
)
gates = st.one_of(
    st.just(GateConfig()),
    st.builds(
        lambda fail, width, rate, hard: GateConfig(
            auto_fail=fail, auto_pass=min(1.0, fail + width), run_pass_rate=rate, hard_gates=hard
        ),
        unit,
        unit,
        unit,
        st.dictionaries(st.sampled_from(METRIC_FIELDS), unit, max_size=2),
    ),
)


def metric_scores(score: st.SearchStrategy[float]) -> st.SearchStrategy[MetricScores]:
    return st.builds(MetricScores, **dict.fromkeys(METRIC_FIELDS, st.one_of(st.none(), score)))


def image_rows(score: st.SearchStrategy[float] = unit) -> st.SearchStrategy[list[ImageScores]]:
    row = st.builds(
        ImageScores,
        image_id=st.sampled_from(IDS),
        seed=st.integers(0, 9),
        metrics=metric_scores(score),
        content_rating=st.sampled_from([None, "safe", "suggestive", "explicit"]),
        hitl_rating=ratings,
        hitl_rater=raters,
        reject_reasons=reasons,
        passed=verdicts,
        duplicate_group=groups,
        refinement=refinements,
    )
    return st.lists(row, max_size=8, unique_by=lambda r: r.image_id)


def _same(a: object, b: object) -> bool:
    """Equal as stored values, NaN included (a model compares NaN unequal to itself)."""
    return _dump(a) == _dump(b)


def _dump(model: object) -> str:
    return json.dumps(model.model_dump(), sort_keys=True)  # type: ignore[attr-defined]


def _group_model(rows: list[ImageScores]) -> list[bool | None]:
    """The test's own roll-up: rows sharing a group id are one unit, every other row is its own."""
    members: dict[object, list[bool | None]] = {}
    for index, row in enumerate(rows):
        key = ("group", row.duplicate_group) if row.duplicate_group is not None else ("alone", index)
        members.setdefault(key, []).append(row.passed)
    return [True if True in v else (None if None in v else False) for v in members.values()]


# ── summarise / group_outcomes / build_verdict ───────────────────────────────


@given(image_rows(), gates)
@example([], GateConfig(run_pass_rate=0.0))  # an empty run fails even when the threshold is 0
def test_the_aggregate_counts_groups_and_the_verdict_is_never_passed_and_pending(
    rows: list[ImageScores], gate: GateConfig
) -> None:
    aggregate, verdict = summarise(rows, gate=gate)
    want = _group_model(rows)
    assert aggregate.n_images == len(rows)
    assert aggregate.n_groups == len(want) <= len(rows)
    assert aggregate.n_passed == want.count(True)
    assert aggregate.n_needs_hitl == want.count(None)
    assert aggregate.n_passed + aggregate.n_needs_hitl <= aggregate.n_groups
    assert aggregate.pass_rate == (want.count(True) / len(want) if want else 0.0)
    assert not (verdict.passed and verdict.pending)
    assert verdict.passed == (bool(want) and aggregate.pass_rate >= gate.run_pass_rate)
    assert sorted(group_outcomes(rows).values(), key=repr) == sorted(want, key=repr)
    if not rows:
        assert not verdict.passed and not verdict.pending


@given(image_rows(), gates)
def test_pending_means_exactly_that_review_could_still_pass_the_run(rows: list[ImageScores], gate: GateConfig) -> None:
    _, verdict = summarise(rows, gate=gate)
    # The best review can do: every undecided image passes.
    best = [row.model_copy(update={"passed": True}) if row.passed is None else row for row in rows]
    # The worst: every undecided image fails.
    worst = [row.model_copy(update={"passed": False}) if row.passed is None else row for row in rows]
    _, best_verdict = summarise(best, gate=gate)
    _, worst_verdict = summarise(worst, gate=gate)
    undecided = any(row.passed is None for row in rows)
    if verdict.passed:
        assert best_verdict.passed and worst_verdict.passed  # a failing review of the rest can't take it back
    assert verdict.pending == (not verdict.passed and best_verdict.passed)
    if not undecided:
        assert not verdict.pending
    assert not best_verdict.pending and not worst_verdict.pending


@given(image_rows(), gates, st.randoms(use_true_random=False), st.one_of(st.none(), unit))
def test_the_aggregate_and_verdict_ignore_row_order(
    rows: list[ImageScores], gate: GateConfig, rng: object, diversity: float | None
) -> None:
    shuffled = list(rows)
    rng.shuffle(shuffled)  # type: ignore[attr-defined]
    aggregate, verdict = summarise(rows, gate=gate, diversity=diversity)
    again, verdict_again = summarise(shuffled, gate=gate, diversity=diversity)
    assert verdict_again == verdict
    assert again.model_dump(exclude={"means"}) == aggregate.model_dump(exclude={"means"})
    # A mean is a float sum, so reordering may move its last digit and no more.
    for metric in METRIC_FIELDS:
        a, b = getattr(aggregate.means, metric), getattr(again.means, metric)
        assert (a is None) == (b is None)
        assert a is None or a == pytest.approx(b, rel=1e-9, abs=1e-12)


@given(image_rows())
def test_an_axis_nobody_scored_has_no_mean_and_a_scored_one_lies_within_its_scores(rows: list[ImageScores]) -> None:
    aggregate, _ = summarise(rows, gate=GateConfig())
    for metric in METRIC_FIELDS:
        scored = [v for row in rows if (v := getattr(row.metrics, metric)) is not None]
        mean = getattr(aggregate.means, metric)
        if not scored:
            assert mean is None
        else:
            assert min(scored) - 1e-9 <= mean <= max(scored) + 1e-9


@given(
    st.builds(
        AggregateScores,
        n_images=st.integers(0, 50),
        n_passed=st.integers(0, 50),
        pass_rate=unit,
        n_groups=st.one_of(st.none(), st.integers(0, 50)),
        n_needs_hitl=st.integers(0, 50),
        diversity=st.one_of(st.none(), unit),
    ),
    gates,
)
@example(AggregateScores(n_images=0, n_passed=0, pass_rate=1.0, n_groups=0), GateConfig(run_pass_rate=0.0))
@example(AggregateScores(n_images=3, n_passed=3, pass_rate=1.0), GateConfig())  # no group count: nothing was scored
def test_build_verdict_is_never_passed_and_pending_for_any_aggregate(
    aggregate: AggregateScores, gate: GateConfig
) -> None:
    """Hand-built aggregates too, whose counts need not agree with each other."""
    verdict = build_verdict(aggregate, gate)
    assert not (verdict.passed and verdict.pending)
    if not aggregate.n_groups:
        assert not verdict.passed  # an empty run never passes, whatever the threshold
    if aggregate.n_needs_hitl == 0:
        assert not verdict.pending
    assert verdict.reasons


# ── apply_hitl ───────────────────────────────────────────────────────────────

# Review re-judges a cleared image from its metrics, so here they may be anything a scorer could return.
any_score = st.one_of(unit, st.floats(allow_nan=True, allow_infinity=True))


@st.composite
def reports(draw: st.DrawFn, *, rolled_up: bool = False) -> EvalReport:
    """A report; with ``rolled_up`` its aggregate, verdict and gate are what scoring would have stored."""
    rows = draw(image_rows(any_score))
    gate = draw(gates)
    if rolled_up or draw(st.booleans()):
        aggregate, verdict = summarise(rows, gate=gate, diversity=draw(st.one_of(st.none(), unit)))
    else:
        aggregate = AggregateScores(n_images=draw(st.integers(0, 20)), n_passed=draw(st.integers(0, 20)), pass_rate=0.5)
        verdict = Verdict(passed=draw(st.booleans()))
    stored_gate = gate if rolled_up else draw(st.one_of(st.none(), st.just(gate)))
    return EvalReport(run_id="run-1", images=rows, aggregate=aggregate, verdict=verdict, gate=stored_gate)


updates = st.lists(
    st.builds(
        HitlImageUpdate, image_id=st.sampled_from(IDS + ["not-in-the-run"]), hitl_rating=ratings, reject_reasons=reasons
    ),
    max_size=6,
)
requests = st.builds(HitlRequest, rater=raters, gate=st.one_of(st.none(), gates), updates=updates)


@given(reports(), st.builds(HitlRequest, rater=raters, gate=st.one_of(st.none(), gates)))
def test_a_review_with_no_updates_changes_no_image_and_rolls_up_under_the_stored_gate(
    report: EvalReport, request: HitlRequest
) -> None:
    out = apply_hitl(report, request)
    stored = report.gate or GateConfig()
    assert all(_same(a, b) for a, b in zip(out.images, report.images, strict=True))
    want_aggregate, want_verdict = summarise(
        report.images, gate=stored, diversity=report.aggregate.diversity, n_images=report.aggregate.n_images
    )
    assert _same(out.aggregate, want_aggregate) and out.verdict == want_verdict
    assert out.gate == stored  # never the request's gate


@given(reports(rolled_up=True), st.builds(HitlRequest, rater=raters, gate=st.one_of(st.none(), gates)))
def test_a_review_with_no_updates_changes_nothing_in_a_scored_report(report: EvalReport, request: HitlRequest) -> None:
    assert _same(apply_hitl(report, request), report)


@given(reports(), requests)
def test_applying_a_review_twice_equals_applying_it_once(report: EvalReport, request: HitlRequest) -> None:
    before = report.model_dump_json()
    once = apply_hitl(report, request)
    assert _same(apply_hitl(once, request), once)
    assert report.model_dump_json() == before  # the input report is copied, not edited


@given(reports(), requests)
@example(
    EvalReport(
        run_id="run-1",
        images=[ImageScores(image_id=IDS[0], seed=0, passed=True, hitl_rating=5, refinement=Refinement(rank=4))],
        aggregate=AggregateScores(n_images=1, n_passed=1, pass_rate=1.0),
        verdict=Verdict(passed=True),
    ),
    HitlRequest(updates=[HitlImageUpdate(image_id=IDS[0], hitl_rating=5, reject_reasons=[RejectReason(code="other")])]),
)
def test_any_reject_reason_fails_the_image_and_clears_its_refinement(report: EvalReport, request: HitlRequest) -> None:
    out = apply_hitl(report, request)
    final = {u.image_id: u for u in request.updates}  # a later update to the same image wins
    for row in out.images:
        update = final.get(row.image_id)
        if update is not None and update.reject_reasons:
            assert row.passed is False
            assert row.refinement is None
            assert row.reject_reasons == update.reject_reasons


@given(reports(), requests)
def test_a_review_sets_each_image_from_its_update_and_leaves_the_others_alone(
    report: EvalReport, request: HitlRequest
) -> None:
    out = apply_hitl(report, request)
    stored = report.gate or GateConfig()
    final = {u.image_id: u for u in request.updates}
    assert [row.image_id for row in out.images] == [row.image_id for row in report.images]
    for before, after in zip(report.images, out.images, strict=True):
        update = final.get(before.image_id)
        if update is None:
            assert _same(after, before)
            continue
        if update.reject_reasons:
            want = False
        elif update.hitl_rating is not None:
            want = update.hitl_rating >= 3
        else:  # retracted: back to the gate's reading of the metrics, under the batch's gate if it names one
            want = gate_image(before.metrics, request.gate or stored)[0]
        assert after.passed is want
        assert after.hitl_rating == update.hitl_rating
        assert after.reject_reasons == update.reject_reasons
        assert after.hitl_rater == (request.rater if request.rater is not None else before.hitl_rater)
        assert _same(after.metrics, before.metrics) and after.duplicate_group == before.duplicate_group
        assert after.refinement == (before.refinement if want is True else None)
    # Every image carrying a refinement after a review that touched it is passing.
    assert all(row.passed is True for row in out.images if row.refinement is not None and row.image_id in final)
    want_aggregate, want_verdict = summarise(
        out.images, gate=stored, diversity=report.aggregate.diversity, n_images=report.aggregate.n_images
    )
    assert _same(out.aggregate, want_aggregate) and out.verdict == want_verdict
    assert out.gate == stored
    assert not (out.verdict.passed and out.verdict.pending)
    assert (
        math.isclose(out.aggregate.pass_rate, out.aggregate.n_passed / out.aggregate.n_groups) if out.images else True
    )
