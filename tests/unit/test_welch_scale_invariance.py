"""Welch inference preserves dimensionless statistics and interval units."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import pytest
from scipy import stats

from omniforge.eda.statistics import StatisticalAnalyzer


@pytest.mark.parametrize("alternative", ["two-sided", "greater", "less"])
@pytest.mark.parametrize("scale", [1.0, 1e-5, 1e-15, 1e-180, 1e180])
def test_welch_matches_unscaled_scipy_reference(
    alternative: Literal["two-sided", "greater", "less"], scale: float,
) -> None:
    a = np.array([3.0, 17.0, 4.0, 10.0])
    b = np.array([1.0, 2.0, 1.0, 1.0, 1.5, 2.0, 0.5, 3.0])
    reference = stats.ttest_ind(a, b, equal_var=False, alternative=alternative)
    expected_interval = reference.confidence_interval(confidence_level=0.95)
    result = StatisticalAnalyzer.two_sample_test(a * scale, b * scale, alternative=alternative)

    assert result.statistic == pytest.approx(reference.statistic, abs=5e-7)
    assert result.p_value == pytest.approx(reference.pvalue, rel=1e-12)
    assert result.details["df"] == pytest.approx(reference.df, rel=1e-12)
    assert result.details["mean_diff"] / scale == pytest.approx(a.mean() - b.mean(), rel=1e-12)
    assert result.effect_size is not None and result.effect_size > 0
    assert result.ci_low is not None and result.ci_high is not None
    assert result.ci_low / scale == pytest.approx(expected_interval.low, rel=1e-10)
    assert result.ci_high / scale == pytest.approx(expected_interval.high, rel=1e-10)


def test_welch_with_one_constant_group_uses_varying_groups_degrees_of_freedom() -> None:
    a = np.full(4, 5e-20)
    b = np.array([1e-20, 2e-20, 3e-20])
    result = StatisticalAnalyzer.two_sample_test(a, b)
    expected_statistic = 3 * math.sqrt(3)
    assert result.details["df"] == 2
    assert result.statistic == pytest.approx(expected_statistic, abs=5e-7)
    assert result.p_value == pytest.approx(2 * stats.t.sf(expected_statistic, 2), rel=1e-12)


@pytest.mark.parametrize("second_level", [2.0, 3.0])
def test_welch_with_two_constant_groups_reports_undefined_inference(second_level: float) -> None:
    result = StatisticalAnalyzer.two_sample_test(np.full(3, 2.0), np.full(5, second_level))
    assert math.isnan(result.statistic)
    assert math.isnan(result.p_value)
    assert result.details["df"] is None
    assert result.effect_size is result.ci_low is result.ci_high is None
    assert not result.reject_null
    assert "zero" in result.interpretation
