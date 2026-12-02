"""Independent numerical audit regressions for ADF, Cramér's V, corrections and PBO."""

from __future__ import annotations

import builtins
from itertools import combinations
from math import comb
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from statsmodels.tsa import stattools

from omniforge.core.exceptions import DataValidationError, EvaluationError
from omniforge.eda.diagnostics import UniversalDiagnosticsSuite
from omniforge.eda.statistics import MultipleTestingMethod, StatisticalAnalyzer
from omniforge.evaluation.validation import CombinatorialPurgedKFold
from omniforge.reporting.live_charts import generate_live_chart


def test_adf_primary_result_and_stationarity_ledger_match_statsmodels() -> None:
    # A random walk separates primary and fallback p-values, unlike white noise at p ≈ 0.
    series = pd.Series(np.random.default_rng(47).normal(size=250).cumsum(), name="signal")
    reference = stattools.adfuller(series, autolag="AIC", result_object=True)
    result = StatisticalAnalyzer.stationarity_test(series)
    assert result.test_name == "augmented_dickey_fuller"
    assert result.statistic == pytest.approx(reference.statistic, abs=1e-6)
    assert result.p_value == pytest.approx(reference.pvalue, abs=1e-12)
    assert result.details == {
        "backend": "statsmodels", "used_lag": reference.lags,
        "nobs": reference.nobs, "critical_values": reference.critical_values,
    }
    assert result.reject_null == (reference.pvalue < result.alpha)
    report = UniversalDiagnosticsSuite().run(series.to_frame().assign(step=np.arange(len(series))), selected_modules=["stationarity_autocorrelation"])
    row, = (row for row in report.hypothesis_ledger if row["family"] == "Stationarity")
    assert row["backend"] == "statsmodels"
    assert row["p_value"] == result.p_value


@pytest.mark.parametrize("missing", ["statsmodels", "statsmodels.tsa._broken_dependency"])
def test_adf_fallback_is_for_absent_statsmodels_not_a_broken_install(monkeypatch: pytest.MonkeyPatch, missing: str) -> None:
    real_import = builtins.__import__

    def import_with_missing_module(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "statsmodels.tsa.stattools":
            raise ModuleNotFoundError(name=missing)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_with_missing_module)
    series = pd.Series(np.random.default_rng(11).normal(size=80))
    if missing == "statsmodels":
        result = StatisticalAnalyzer.stationarity_test(series)
        assert result.test_name == "augmented_dickey_fuller_mackinnon"
        assert result.details["backend"] == "numpy_mackinnon"
        assert result.reject_null is True
    else:
        with pytest.raises(EvaluationError, match="load the statsmodels ADF backend"):
            StatisticalAnalyzer.stationarity_test(series)


def test_adf_accepts_legacy_statsmodels_tuple_without_silently_falling_back(monkeypatch: pytest.MonkeyPatch) -> None:
    def legacy_adfuller(values: np.ndarray, *, autolag: str) -> tuple[float, float, int, int, dict[str, float], float]:
        assert autolag == "AIC"
        return -3.5, 0.02, 2, len(values) - 3, {"5%": -2.9}, 7.0

    monkeypatch.setattr(stattools, "adfuller", legacy_adfuller)
    result = StatisticalAnalyzer.stationarity_test(pd.Series(np.arange(20)))
    assert result.test_name == "augmented_dickey_fuller"
    assert result.statistic == -3.5 and result.p_value == 0.02 and result.reject_null
    assert result.details == {"backend": "statsmodels", "used_lag": 2, "nobs": 17, "critical_values": {"5%": -2.9}}


@pytest.mark.parametrize("failure", [TypeError, AttributeError])
def test_installed_adf_failure_is_not_silently_retried_or_approximated(
    monkeypatch: pytest.MonkeyPatch, failure: type[Exception],
) -> None:
    calls = 0

    def fail(*_args: Any, **_kwargs: Any) -> None:
        nonlocal calls
        calls += 1
        raise failure("backend failed")

    monkeypatch.setattr(stattools, "adfuller", fail)
    with pytest.raises(EvaluationError, match="ADF test could not be completed") as caught:
        StatisticalAnalyzer.stationarity_test(pd.Series(np.arange(20)))
    assert isinstance(caught.value.__cause__, failure)
    assert calls == 1


@pytest.mark.parametrize("counts", [np.array([[18, 182], [32, 168]]), np.array([[1, 2], [4, 1]])])
def test_live_chart_and_diagnostics_share_uncorrected_cramers_v(counts: np.ndarray) -> None:
    i, j = np.indices(counts.shape)
    df = pd.DataFrame({"shift": np.repeat(np.array(["day", "night"])[i.ravel()], counts.ravel()),
                       "outcome": np.repeat(np.array(["defect", "pass"])[j.ravel()], counts.ravel())})
    report = UniversalDiagnosticsSuite().run(df, selected_modules=["correlation_association"])
    row, = (row for row in report.hypothesis_ledger if row["family"] == "Categorical Association")
    chart = generate_live_chart({"uap_df": df}, chart_id="stacked_composition_bar", studio_id="04",
                                feature_x="shift", group_col="outcome")
    pearson = stats.chi2_contingency(counts, correction=False)
    yates = stats.chi2_contingency(counts, correction=True)
    expected_v = round(float(np.sqrt(pearson.statistic / counts.sum())), 4)
    assert expected_v != round(float(np.sqrt(yates.statistic / counts.sum())), 4)
    assert chart["kpis"]["Cramér's V"] == row["effect_size"] == expected_v
    assert chart["analysis_scope"]["effect_size_variant"] == row["effect_size_variant"] == "uncorrected_pearson_cramers_v"
    assert chart["analysis_scope"]["p_value_method"] == "yates_corrected_chi_square"
    assert chart["kpis"]["Chi-Square p-value"] == round(float(yates.pvalue), 6)
    assert "uncorrected Pearson" in chart["subtitle"] and "Yates-corrected" in chart["subtitle"]
    if (yates.expected_freq < 5).any():
        assert row["p_value_method"] == "fisher_exact_two_sided"
        assert row["p_value"] == pytest.approx(stats.fisher_exact(counts).pvalue)
    else:
        assert row["p_value_method"] == "yates_corrected_chi_square"
        assert row["p_value"] == pytest.approx(yates.pvalue)


@pytest.mark.parametrize("method,p_values", [("fdr_by", [0.01, 0.02, 0.5]), ("garbage", []), ("garbage", [float("nan")])])
def test_unknown_adjustment_method_errors_even_with_no_evaluable_values(method: str, p_values: list[float]) -> None:
    with pytest.raises(DataValidationError, match="Unsupported multiple-testing adjustment method") as caught:
        StatisticalAnalyzer.adjust_p_values(p_values, method=cast(MultipleTestingMethod, method))
    assert caught.value.suggestions == ["Choose one of: none, bonferroni, holm, fdr_bh."]


@pytest.mark.parametrize("has_edge", [False, True])
def test_compute_pbo_matches_independent_cscv(has_edge: bool) -> None:
    periods, strategies, blocks = 480, 12, 8
    returns = np.random.default_rng(7).normal(0.0, 0.01, (periods, strategies))
    if has_edge:
        returns[:, 0] += 0.01
    partitions = np.arange(periods).reshape(blocks, -1)
    is_scores, oos_scores, logits = [], [], []
    for half in combinations(range(blocks), blocks // 2):
        membership = np.isin(np.arange(blocks), half)
        train, test = (returns[indices.ravel()] for indices in (partitions[membership], partitions[~membership]))
        is_sharpe = train.mean(axis=0) / train.std(axis=0, ddof=1)
        oos_sharpe = test.mean(axis=0) / test.std(axis=0, ddof=1)
        winner = int(is_sharpe.argmax())
        rank = stats.rankdata(oos_sharpe)[winner]
        logits.append(float(np.log(rank / (strategies + 1 - rank))))
        is_scores.append(float(is_sharpe[winner]))
        oos_scores.append(float(oos_sharpe[winner]))
    fit = stats.linregress(is_scores, oos_scores)
    result = CombinatorialPurgedKFold.compute_pbo(pd.DataFrame(returns), n_partitions=blocks)
    assert result["n_combinations"] == comb(blocks, blocks // 2)
    assert result["pbo"] == pytest.approx(np.mean(np.array(logits) <= 0), abs=5.1e-7)
    assert result["median_rank_logit"] == pytest.approx(np.median(logits), abs=5.1e-7)
    assert result["probability_of_oos_loss"] == pytest.approx(np.mean(np.array(oos_scores) < 0), abs=5.1e-7)
    assert result["degradation_slope"] == pytest.approx(fit.slope, abs=5.1e-7)
    assert result["degradation_intercept"] == pytest.approx(fit.intercept, abs=5.1e-7)
    if has_edge:
        assert result["pbo"] == 0.0
    else:
        assert 0.0 < result["pbo"] < 1.0
