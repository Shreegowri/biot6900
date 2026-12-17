"""Planning calculations use hypothetical effects and published worked examples."""
import pytest

from audit.precision import illustrative_interval, logistic_plan


def test_riley_2020_published_examples():
    assert logistic_plan(.30, 10, .10)["B2_probability_error"] == 461
    # Unrounded equation gives 1698.0374. The text reports 1698 using
    # nearest-integer rounding. A minimum in this project rounds upward.
    assert logistic_plan(.30, 20, .10)["B3_shrinkage"] == 1699


def test_guard_against_impossible_signal_or_unusable_pair_count():
    with pytest.raises(ValueError):
        logistic_plan(.01, 16, .5)
    with pytest.raises(ValueError):
        illustrative_interval(3)
    assert illustrative_interval(15)[0] < 0 < illustrative_interval(19)[0]
