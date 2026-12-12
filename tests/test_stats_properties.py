"""Property tests for the pass-rate statistics (#233).

``normal_ppf`` is checked against the standard library's own inverse normal CDF (a second implementation, so
the property is agreement with it). ``wilson_interval`` is checked for what any confidence interval on a
proportion must do: stay in ``[0, 1]``, contain the observed proportion, and move up as successes rise.
"""

from __future__ import annotations

import math
import statistics

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from argus_proof.stats import normal_ppf, wilson_interval, wilson_lower_bound

# The approximation's stated accuracy (about 1e-9 relative, see stats.py), with room to spare.
PPF_TOLERANCE = 1e-8

probabilities = st.floats(min_value=0.0, max_value=1.0, exclude_min=True, exclude_max=True)
# Up to 1 - 1e-12: closer to 1 than a float's spacing there, the two-sided quantile `1 - (1 - c) / 2` is 1.0.
confidences = st.floats(min_value=0.0, max_value=1.0 - 1e-12, exclude_min=True)


@st.composite
def counts(draw: st.DrawFn) -> tuple[int, int]:
    """``(successes, n)`` with ``0 <= successes <= n`` and ``n >= 1``, small runs and large ones alike."""
    n = draw(st.one_of(st.integers(1, 60), st.integers(1, 10**7)))
    return draw(st.integers(0, n)), n


@given(probabilities)
@example(0.02425)  # the lower seam between the tail and central approximations
@example(1 - 0.02425)
@example(0.5)
@example(5e-324)
@example(1 - 2**-53)
def test_normal_ppf_agrees_with_the_standard_library(p: float) -> None:
    want = statistics.NormalDist().inv_cdf(p)
    assert normal_ppf(p) == pytest.approx(want, rel=PPF_TOLERANCE, abs=PPF_TOLERANCE)


@given(probabilities, probabilities)
def test_normal_ppf_never_falls_as_p_rises(p: float, q: float) -> None:
    lo, hi = sorted((p, q))
    # Within the approximation's own error two close quantiles may swap, never by more.
    assert normal_ppf(lo) <= normal_ppf(hi) + PPF_TOLERANCE * max(1.0, abs(normal_ppf(hi)))


@given(st.floats(allow_nan=True, allow_infinity=True).filter(lambda p: not 0.0 < p < 1.0))
@example(0.0)
@example(1.0)
@example(math.nan)
def test_normal_ppf_refuses_everything_outside_the_open_unit_interval(p: float) -> None:
    with pytest.raises(ValueError):
        normal_ppf(p)


@given(counts(), confidences)
@example((6, 6), 0.95)  # the upper bound once came out one float under 1.0
@example((0, 21), 0.95)  # the lower bound once came out one float over 0.0
@example((0, 1), 0.95)
@example((1, 1), 0.95)
def test_the_wilson_interval_is_in_range_and_holds_the_observed_proportion(
    pair: tuple[int, int], confidence: float
) -> None:
    successes, n = pair
    lo, hi = wilson_interval(successes, n, confidence)
    assert 0.0 <= lo <= successes / n <= hi <= 1.0
    assert wilson_lower_bound(successes, n, confidence) == lo


@given(counts(), confidences)
@example((5, 6), 0.95)
@example((0, 21), 0.95)
def test_the_wilson_bounds_never_fall_as_successes_rise(pair: tuple[int, int], confidence: float) -> None:
    successes, n = pair
    successes = min(successes, n - 1)  # there is a next count to compare with
    lo, hi = wilson_interval(successes, n, confidence)
    lo_next, hi_next = wilson_interval(successes + 1, n, confidence)
    assert lo <= lo_next
    assert hi <= hi_next


@given(st.integers(1, 400), confidences)
def test_the_wilson_lower_bound_rises_across_a_whole_run(n: int, confidence: float) -> None:
    bounds = [wilson_lower_bound(s, n, confidence) for s in range(n + 1)]
    assert bounds == sorted(bounds)
    assert bounds[0] == 0.0


@given(counts(), confidences)
def test_the_wilson_interval_mirrors_when_successes_and_failures_swap(pair: tuple[int, int], confidence: float) -> None:
    successes, n = pair
    lo, hi = wilson_interval(successes, n, confidence)
    mirror_lo, mirror_hi = wilson_interval(n - successes, n, confidence)
    assert lo == pytest.approx(1.0 - mirror_hi, abs=1e-9)
    assert hi == pytest.approx(1.0 - mirror_lo, abs=1e-9)


@given(counts(), confidences, confidences)
def test_more_confidence_never_narrows_the_wilson_interval(pair: tuple[int, int], c1: float, c2: float) -> None:
    successes, n = pair
    low_c, high_c = sorted((c1, c2))
    narrow = wilson_interval(successes, n, low_c)
    wide = wilson_interval(successes, n, high_c)
    assert wide[0] <= narrow[0] + 1e-9 and narrow[1] <= wide[1] + 1e-9


@given(confidences)
def test_no_evidence_is_the_widest_interval(confidence: float) -> None:
    assert wilson_interval(0, 0, confidence) == (0.0, 1.0)


@given(st.integers(0, 50), st.integers(1, 50), st.booleans(), confidences)
def test_successes_outside_the_run_are_refused(n: int, by: int, below: bool, confidence: float) -> None:
    successes = -by if below else n + by
    with pytest.raises(ValueError):
        wilson_interval(successes, n, confidence)
