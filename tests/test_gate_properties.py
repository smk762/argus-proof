"""Property tests for the image gate (#233).

Scorers are meant to return a score in ``[0, 1]`` or ``None``, but the gate is what stands between a scorer
that misbehaves and an auto-pass, so the scores here may also be NaN, infinite or far outside the range.
"""

from __future__ import annotations

import math

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from argus_proof.models import GateConfig, MetricScores
from argus_proof.scoring.base import METRIC_FIELDS
from argus_proof.scoring.gate import composite_score, gate_image

NAN, INF = math.nan, math.inf

unit = st.floats(min_value=0.0, max_value=1.0)
# Any score a scorer could hand over: missing, in range, or broken.
any_score = st.one_of(
    st.none(), unit, st.floats(allow_nan=True, allow_infinity=True), st.sampled_from([NAN, INF, -INF])
)
any_metrics = st.builds(MetricScores, **dict.fromkeys(METRIC_FIELDS, any_score))
metric_names = st.sampled_from(METRIC_FIELDS)


@st.composite
def bands(draw: st.DrawFn) -> tuple[float, float]:
    """``(auto_fail, auto_pass)`` with ``auto_fail <= auto_pass``."""
    lo, hi = sorted((draw(unit), draw(unit)))
    return lo, hi


def gate_configs(weights: st.SearchStrategy[float]) -> st.SearchStrategy[GateConfig]:
    return st.builds(
        lambda band, w, hard: GateConfig(weights=w, auto_fail=band[0], auto_pass=band[1], hard_gates=hard),
        bands(),
        st.dictionaries(metric_names, weights),
        st.dictionaries(metric_names, st.floats(min_value=-1.0, max_value=2.0)),
    )


# Weights a person might configure, and ones nobody should: zero, negative, huge.
any_weight = st.one_of(
    st.sampled_from([0.0, 1.0]), st.floats(min_value=-5.0, max_value=5.0), st.floats(allow_nan=False)
)
any_config = gate_configs(any_weight)
positive_weight = st.floats(min_value=1e-3, max_value=1e3)


def _breaches(metrics: MetricScores, config: GateConfig) -> list[str]:
    """The test's own reading of the hard gates: a scored metric that is not a finite number at or above its floor."""
    out = []
    for metric, floor in config.hard_gates.items():
        value = getattr(metrics, metric)
        if value is not None and not (math.isfinite(value) and value >= floor):
            out.append(metric)
    return out


@given(
    any_metrics, any_config, metric_names, st.sampled_from([NAN, INF, -INF]), st.floats(min_value=-1.0, max_value=2.0)
)
@example(MetricScores(identity=0.9), GateConfig(), "identity", NAN, 0.5)
@example(MetricScores(), GateConfig(), "safety", INF, 0.0)  # +inf is above every floor, and still not a score
def test_a_non_finite_score_on_a_hard_gated_metric_always_fails(
    metrics: MetricScores, config: GateConfig, metric: str, bad: float, floor: float
) -> None:
    config = config.model_copy(update={"hard_gates": {**config.hard_gates, metric: floor}})
    metrics = metrics.model_copy(update={metric: bad})
    passed, reasons = gate_image(metrics, config)
    assert passed is False
    assert any(metric in (r.note or "") for r in reasons)


@given(any_metrics, any_config)
@example(MetricScores(identity=0.2, clip_score=1.0), GateConfig(hard_gates={"identity": 0.5}))
def test_a_pass_means_no_hard_gate_breach_and_a_composite_at_the_auto_pass_level(
    metrics: MetricScores, config: GateConfig
) -> None:
    passed, reasons = gate_image(metrics, config)
    breaches = _breaches(metrics, config)
    if breaches:
        assert passed is False
        assert len(reasons) == len(breaches)  # one reason per breached metric
    if passed is True:
        composite = composite_score(metrics, config)
        assert not breaches
        assert composite is not None and math.isfinite(composite) and composite >= config.auto_pass
        assert reasons == []


@given(any_metrics, any_config)
def test_a_fail_always_says_why_and_an_undecided_image_has_no_reasons(
    metrics: MetricScores, config: GateConfig
) -> None:
    passed, reasons = gate_image(metrics, config)
    assert (passed is False) == bool(reasons)
    if passed is False and not _breaches(metrics, config):
        composite = composite_score(metrics, config)
        assert composite is not None and composite <= config.auto_fail
    if passed is None:
        composite = composite_score(metrics, config)
        # Undecided: nothing to judge on, a composite inside the band, or one that is not a number.
        assert composite is None or math.isnan(composite) or config.auto_fail < composite < config.auto_pass


@given(any_metrics, any_config, metric_names, any_weight.filter(bool), st.sampled_from([NAN, INF, -INF]))
@example(MetricScores(identity=1.0, clip_score=1.0), GateConfig(auto_pass=0.0, auto_fail=0.0), "identity", 1.0, NAN)
@example(MetricScores(clip_score=0.0, aesthetic=0.0, safety=0.0), GateConfig(), "identity", 1.0, INF)
@example(MetricScores(clip_score=0.0), GateConfig(weights={"clip_score": 1.0}), "identity", -1.0, -INF)
def test_a_non_finite_score_on_a_weighted_metric_never_passes(
    metrics: MetricScores, config: GateConfig, metric: str, weight: float, bad: float
) -> None:
    # Any weight but 0: a metric with no weight, or weight 0, is not in the composite.
    config = config.model_copy(update={"weights": {**config.weights, metric: weight}})
    metrics = metrics.model_copy(update={metric: bad})
    passed, _ = gate_image(metrics, config)
    assert passed is not True


@given(
    st.builds(MetricScores, **dict.fromkeys(METRIC_FIELDS, st.one_of(st.none(), st.floats(-1e6, 1e6)))),
    gate_configs(positive_weight),
)
@example(MetricScores(identity=0.1, clip_score=0.1, aesthetic=0.1), GateConfig())
def test_with_positive_weights_the_composite_lies_between_the_smallest_and_largest_weighted_score(
    metrics: MetricScores, config: GateConfig
) -> None:
    present = [v for m in config.weights if (v := getattr(metrics, m)) is not None]
    composite = composite_score(metrics, config)
    if not present:
        assert composite is None  # nothing weighted was scored: no phantom zero
        return
    assert composite is not None
    # A weighted mean, so within the scores' range up to float rounding of the sum.
    slack = 1e-9 * max(1.0, max(abs(v) for v in present))
    assert min(present) - slack <= composite <= max(present) + slack


@given(any_metrics, gate_configs(positive_weight), metric_names)
def test_a_metric_that_was_not_scored_does_not_move_the_composite(
    metrics: MetricScores, config: GateConfig, metric: str
) -> None:
    """Dropping a weight whose metric is ``None`` changes nothing: the weights renormalise over what is present."""
    metrics = metrics.model_copy(update={metric: None})
    without = config.model_copy(update={"weights": {m: w for m, w in config.weights.items() if m != metric}})
    assert composite_score(metrics, config) == pytest.approx(composite_score(metrics, without), nan_ok=True)
    assert gate_image(metrics, config)[0] == gate_image(metrics, without)[0]


@given(st.dictionaries(metric_names, unit, min_size=1), gate_configs(positive_weight), st.data())
def test_a_better_score_never_turns_a_pass_into_anything_else(
    scores: dict[str, float], config: GateConfig, data: st.DataObject
) -> None:
    """With in-range scores and positive weights the gate is monotone: raising one score can't lose a pass."""
    metric = data.draw(st.sampled_from(sorted(scores)))
    better = data.draw(st.floats(min_value=scores[metric], max_value=1.0))
    before = gate_image(MetricScores(**scores), config)[0]
    after = gate_image(MetricScores(**{**scores, metric: better}), config)[0]
    rank = {False: 0, None: 1, True: 2}
    # Rounding in the weighted sum is far below any band a config sets; equal scores must give equal verdicts.
    if better == scores[metric]:
        assert after == before
    elif before is True:
        composite = composite_score(MetricScores(**{**scores, metric: better}), config)
        assert after is True or composite == pytest.approx(config.auto_pass)
    else:
        assert rank[after] >= rank[before] or composite_score(MetricScores(**scores), config) == pytest.approx(
            config.auto_fail
        )
