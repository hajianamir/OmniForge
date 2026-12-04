"""Phase 3 counterexamples against the verified Phase 2 wheel."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import pytest

from omniforge.core.exceptions import EvaluationError
from omniforge.core.types import DriftStatus
from omniforge.evaluation.backtesting import BacktestingEngine
from omniforge.evaluation.metrics import MetricsEvaluator
from omniforge.mlops.drift import DriftDetector
from omniforge.reporting.live_charts import _discretize_series


@pytest.mark.parametrize(("observed", "reason"), [(0, "insufficient_observed_samples"), (5, "material_exclusion")])
def test_categorical_missingness_is_not_silent_or_healthy(observed: int, reason: str) -> None:
    reference = pd.DataFrame({"region": pd.Categorical(["A", "B"] * 5), "stable": range(10)})
    current = reference.assign(region=pd.Categorical((["A", "B"] * 3)[:observed] + [None] * (10 - observed)))
    report = DriftDetector().detect(reference, current)
    feature, stable = report.features
    assert report.overall_status == feature.status == DriftStatus.UNKNOWN
    assert report.assessed_feature_count == 1 and report.unavailable_feature_count == 1
    assert stable.status == DriftStatus.HEALTHY
    assert feature.unavailable_reason == reason
    assert feature.current_coverage is not None
    assert feature.current_coverage.observed == observed
    assert feature.current_coverage.missing_fraction == (10 - observed) / 10
    assert feature.psi is feature.chi2_p_value is feature.js_divergence is None


def test_categorical_drift_retains_observed_support_with_small_missingness() -> None:
    reference = pd.DataFrame({"region": pd.Categorical(["A"] * 9 + [None], categories=["A", "unknown"])})
    current = pd.DataFrame({"region": pd.Categorical(["B"] * 9 + [None], categories=["B", "unknown"])})
    feature = DriftDetector().detect(reference, current).features[0]
    assert feature.status == DriftStatus.CRITICAL and feature.js_divergence == 1.0
    assert feature.current_coverage is not None and feature.current_coverage.observed == 9
    assert feature.dtype == "category"


def test_categorical_chart_keeps_missing_and_literal_marker_distinct() -> None:
    series = pd.Series(pd.Categorical([None, "Missing", "Other", "a", "b", "c", "d", "a"]))
    groups = _discretize_series(series, max_bins=3)
    assert groups.index.equals(series.index)
    assert groups.notna().all()
    assert groups.iloc[0] not in groups.iloc[1:].tolist()
    assert groups.iloc[3] == groups.iloc[7]
    assert groups.iloc[2] != groups.iloc[6]


class _LabeledClassifier:
    classes_ = np.array(["no", "yes"])

    def predict(self, X: pd.DataFrame) -> pd.Series:
        return pd.Series(["yes", "no", "yes", "no"], index=[44, 11, 22, 33])

    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({"yes": [0.7, 0.8, 0.1, 0.25], "no": [0.3, 0.2, 0.9, 0.75]}, index=[22, 44, 11, 33])


def test_classifier_aligns_labeled_predictions_probabilities_and_outcomes() -> None:
    X = pd.DataFrame({"x": range(4)}, index=[11, 22, 33, 44])
    outcomes = pd.Series(["no", "yes", "no", "yes"], index=[33, 44, 11, 22])
    scored = MetricsEvaluator.evaluate_classifier(_LabeledClassifier(), X, outcomes)
    assert scored["accuracy"] == scored["auc_roc"] == 1.0
    assert scored["log_loss"] == round(-math.log(0.9 * 0.7 * 0.75 * 0.8) / 4, 6)


@pytest.mark.parametrize("row_ids", [[11, 22, 33, 110], [11, 22, 33, 33]])
def test_classifier_refuses_wrong_or_ambiguous_prediction_row_ids(row_ids: list[int]) -> None:
    class WrongRows(_LabeledClassifier):
        def predict(self, X: pd.DataFrame) -> pd.Series:
            return super().predict(X).set_axis(row_ids)

    X = pd.DataFrame({"x": range(4)}, index=[11, 22, 33, 44])
    with pytest.raises(EvaluationError, match="row identit"):
        MetricsEvaluator.evaluate_classifier(WrongRows(), X, np.array(["no", "yes", "no", "yes"]))


def test_classifier_rejects_wrong_probability_labels_without_losing_point_metrics() -> None:
    class WrongClasses(_LabeledClassifier):
        def predict(self, X: pd.DataFrame) -> pd.Series:
            return super().predict(X).reindex(X.index)

        def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
            return super().predict_proba(X).reindex(X.index).rename(columns={"yes": "other"})

    X = pd.DataFrame({"x": range(4)}, index=[11, 22, 33, 44])
    scored = MetricsEvaluator.evaluate_classifier(WrongClasses(), X, np.array(["no", "yes", "no", "yes"]))
    assert scored["accuracy"] == 1.0
    assert "probability_error" in scored and "log_loss" not in scored


def test_walk_forward_mase_and_forecaster_receive_distinct_observed_and_filled_inputs() -> None:
    fits: list[np.ndarray] = []
    prediction_horizons: list[int] = []

    class Spy:
        def fit(self, y: np.ndarray) -> None:
            fits.append(y.copy())

        def predict(self, horizon: int) -> np.ndarray:
            prediction_horizons.append(horizon)
            return np.full(horizon, 17.0)

    # Only original training pair (10,14) is finite and consecutive. The
    # internal gap is filled from 14 for fitting, but is not part of MASE.
    result = BacktestingEngine().walk_forward_forecast(
        np.array([np.nan, 10, 14, np.nan, 20, 10_000, 25, np.nan]), Spy,
        initial_train_size=5, horizon=2, step_size=2, gap=1,
    )
    assert len(fits) == 1 and prediction_horizons == [3]
    np.testing.assert_array_equal(fits[0], [10, 14, 14, 20])
    fold = result["fold_metrics"][0]
    assert fold["mase"] == 8 / 4 and fold["evaluation_observed"] == 1
    assert fold["train_start_index"] == 1
    assert result["causal_imputation_policy"] == "trim_leading_then_forward_fill_within_training_window"


@pytest.mark.parametrize(
    ("prices", "signals", "expected"),
    [([1, 16, 8], [1, 1, 0], (7.0, 7.0, -0.5, 1)), ([10, 30, 10, 100], [-1, 1, 1, 0], (-1.0, 9.0, -1.0, 3))],
)
def test_trading_headlines_and_risk_share_the_same_wealth_path(prices: list[int], signals: list[int], expected: Any) -> None:
    result = BacktestingEngine.backtest_trading_signals(
        np.array(prices), np.array(signals), transaction_cost_bps=0, slippage_bps=0, periods_per_year=len(prices) - 1,
    )
    cumulative, benchmark, drawdown, duration = expected
    assert result["cumulative_return"] == result["cagr"] == cumulative
    assert result["buy_and_hold_return"] == benchmark
    assert result["excess_return_vs_buy_and_hold"] == cumulative - benchmark
    assert result["max_drawdown"] == drawdown
    assert result["max_drawdown_duration_periods"] == duration


def test_fallback_cleaning_reports_the_per_column_method_and_changed_cells() -> None:
    from omniforge.data.cleaning import CleaningConfig, DataCleaner

    cleaner = DataCleaner(CleaningConfig(
        numeric_imputation="knn", drop_high_missing_cols=False, drop_exact_duplicates=False,
        outlier_method="none", infer_types=False, constant_fill_numeric=7,
    ))
    frame = pd.DataFrame({"feature": [2.0, 10.0, np.nan, 12.0], "never_seen": np.full(4, np.nan)})
    output, report = cleaner.fit_transform(frame)
    assert output["feature"].iloc[2] == 10 and output["never_seen"].tolist() == [7.0] * 4
    assert report.requested_numeric_imputation == "knn"
    assert report.numeric_imputation_by_column == {"feature": {"median": 1}, "never_seen": {"constant": 4}}
    assert report.effective_numeric_imputation == "mixed"


def test_multivariate_cleaning_discloses_replacement_not_boundary_clipping() -> None:
    from omniforge.data.cleaning import CleaningConfig, DataCleaner

    training = pd.DataFrame({"x": np.linspace(-1, 1, 32), "y": np.linspace(20, 30, 32)})
    cleaner = DataCleaner(CleaningConfig(
        numeric_imputation="none", categorical_imputation="none", drop_exact_duplicates=False,
        outlier_method="isolation_forest", outlier_action="clip", infer_types=False,
    )).fit(training)
    output, report = cleaner.transform(pd.DataFrame({"x": [900.0], "y": [-800.0]}))
    assert report.outliers_detected == {"__multivariate__": 1}
    np.testing.assert_allclose(output.iloc[0], training.median())
    assert report.outlier_action_applied == "replace_with_training_median"
    assert report.requested_outlier_action == "clip"


def test_clustering_records_failed_candidate_without_fabricating_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    from omniforge.models.clustering.clusterer import ClusteringEngine

    original = ClusteringEngine.fit_predict_with_profile

    def fail_gmm(self, *args, **kwargs):
        if self.algorithm == "gmm":
            raise RuntimeError("private diagnostic")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(ClusteringEngine, "fit_predict_with_profile", fail_gmm)
    x = np.r_[np.arange(8.0), np.arange(8.0) + 100]
    result = ClusteringEngine.compare_algorithms(pd.DataFrame({"x": x, "y": 2 * x}), n_clusters=2)
    assert set(result["algorithm"]) == {"kmeans", "agglomerative", "gmm", "birch", "dbscan"}
    record = result.set_index("algorithm").loc["gmm"]
    assert record["status"] == "failed" and not record["rank_eligible"]
    assert pd.isna(record["silhouette"]) and pd.isna(record["rank"])
    assert "private diagnostic" not in record["error"]
    assert (result["rank"] == 1).sum() == 1


def test_offline_carbon_discloses_missing_vintage_and_configured_override() -> None:
    from omniforge.core.carbon import CarbonTracker

    for kwargs, label in (({}, "legacy_undocumented"), ({"grid_intensity_g_per_kwh": 125}, "caller_configured")):
        with CarbonTracker(**kwargs) as tracked:
            pass
        report = tracked.report
        assert report is not None
        provenance = report.metadata["grid_intensity_provenance"]
        assert provenance["source"] == label and provenance["reference_year"] is None
        assert provenance["applied_to_emissions"] is True
        assert report.emissions_g_co2eq == pytest.approx(report.energy_kwh * report.grid_intensity_g_per_kwh, abs=2e-6)


def test_cluster_k_search_keeps_failed_k_and_uses_successful_neighbors(monkeypatch: pytest.MonkeyPatch) -> None:
    from omniforge.models.clustering.clusterer import ClusteringEngine

    original = ClusteringEngine._build_and_fit

    def selective_fit(self, matrix):
        if self.n_clusters == 3:
            raise RuntimeError("private candidate trace")
        return original(self, matrix)

    monkeypatch.setattr(ClusteringEngine, "_build_and_fit", selective_fit)
    x = np.r_[np.arange(12.0), np.arange(12.0) + 100]
    report = ClusteringEngine.auto_select_k(pd.DataFrame({"x": x, "y": x**2}), k_min=2, k_max=4)
    assert [row["k"] for row in report["curve"]] == [2, 3, 4]
    failure = report["curve"][1]
    assert failure["status"] == "failed" and failure["silhouette"] is None
    assert "private candidate trace" not in failure["error"]
    assert report["best_k"] == 2


def test_forecast_selection_receives_raw_training_history_for_seasonal_mase(monkeypatch: pytest.MonkeyPatch) -> None:
    from omniforge.forecasting import engine

    observed = np.arange(40.0) + 100
    observed[[0, 5, 6, 10, 36]] = np.nan
    # Validation is [36:40]; embargo is [34:36]. Internal gaps must retain
    # their original positions, and neither embargo nor validation is eligible.
    reference = observed[:34]
    score = engine._forecast_metrics
    checked: list[float] = []

    def scoring(y_true, y_pred, *args, y_train_ref=None, seasonal_period=1, **kwargs):
        result = score(y_true, y_pred, *args, y_train_ref=y_train_ref, seasonal_period=seasonal_period, **kwargs)
        if y_train_ref is not None:
            np.testing.assert_array_equal(y_train_ref, reference)
            seasonal_errors = [abs(b - a) for a, b in zip(reference[:-3], reference[3:], strict=True)
                               if math.isfinite(a) and math.isfinite(b)]
            errors = [abs(a - b) for a, b in zip(y_true, y_pred, strict=True) if math.isfinite(a)]
            expected = (sum(errors) / len(errors)) / (sum(seasonal_errors) / len(seasonal_errors))
            assert result["mase"] == round(expected, 6)
            checked.append(expected)
        return result

    monkeypatch.setattr(engine, "_forecast_metrics", scoring)
    report = engine.ForecastingEngine(seasonal_period=3, gap=2, include_deep=False, include_foundation=False, n_cv_splits=0).forecast(
        pd.DataFrame({"outcome": observed}), target_col="outcome", horizon=4, validation_horizon=4,
    )
    assert checked and any("mase" in row for row in report.leaderboard if row["family"] != "baseline")


def test_ecdf_chart_counts_distinct_literal_and_missing_categories() -> None:
    from omniforge.reporting.live_charts import generate_live_chart
    from omniforge.ui.state import default_workspace_dict, load_new_dataset

    df = pd.DataFrame({"x": np.r_[np.arange(4), np.arange(100, 104)], "group": pd.Categorical(["Missing"] * 4 + [None] * 4)})
    state = default_workspace_dict()
    load_new_dataset(state, df, "ECDF", "test", default_targets=["group"])
    report = generate_live_chart(state, chart_id="empirical_ecdf_ks", feature_x="x", group_col="group")
    assert report["analysis_scope"]["groups_displayed"] == 2
    assert sorted(series["n"] for series in report["data"]["series"]) == [4, 4]
    assert report["data"]["ks_stat"] == 1.0


def test_trading_costs_match_decimal_buy_and_hold_and_realized_wealth() -> None:
    from decimal import Decimal

    prices = [100, 120, 96, 108, 81]
    signals = [1, 0, -1, -1, 0]
    asset = Decimal(1)
    wealth = Decimal(1)
    last = 0
    for (a, b), position in zip(zip(prices[:-1], prices[1:], strict=True), signals[:-1], strict=True):
        asset *= Decimal(b) / Decimal(a)
        r = Decimal(position) * (Decimal(b) / Decimal(a) - 1) - Decimal(abs(position - last)) * Decimal("0.002")
        wealth *= 1 + r
        last = position
    report = BacktestingEngine.backtest_trading_signals(
        np.asarray(prices), np.asarray(signals), transaction_cost_bps=15, slippage_bps=5, periods_per_year=4,
    )
    assert report["cumulative_return"] == report["cagr"] == round(float(wealth - 1), 6)
    assert report["buy_and_hold_return"] == round(float(asset - 1), 6)
    assert report["excess_return_vs_buy_and_hold"] == round(float(wealth - asset), 6)
    assert report["ruined_at_period"] is None


def test_walk_forward_rejects_multi_output_and_overlong_predictions() -> None:
    for output in (np.zeros((2, 2)), np.zeros(4)):
        class Forecaster:
            def fit(self, y):
                pass

            def predict(self, n, model_output=output):
                return model_output

        with pytest.raises(EvaluationError, match="one prediction"):
            BacktestingEngine().walk_forward_forecast(
                np.arange(9.0), Forecaster, initial_train_size=6, horizon=2, step_size=1, gap=1,
            )


def test_trading_recovers_after_a_large_but_nonzero_buy_and_hold_price_drop() -> None:
    report = BacktestingEngine.backtest_trading_signals(
        np.array([1e16, 1.0, 1e16]), np.ones(3), transaction_cost_bps=0, slippage_bps=0, periods_per_year=2,
    )
    assert report["cumulative_return"] == report["cagr"] == report["buy_and_hold_return"] == 0
    assert report["ruined_at_period"] is None
    assert report["max_drawdown_duration_periods"] == 1


def test_signed_tail_risk_matches_an_independent_fractional_mass_oracle() -> None:
    from fractions import Fraction

    from omniforge.core.tail_risk import empirical_tail_risk

    rng = np.random.default_rng(83)
    fraction = Fraction(1, 20)
    for _ in range(100):
        values = rng.integers(-20, 21, int(rng.integers(1, 120))).tolist()
        sorted_values = sorted(values)
        n = len(values)
        edges = [Fraction(i, n) for i in range(n + 1)]

        intervals = list(zip(sorted_values, edges[:-1], edges[1:], strict=True))

        def integral(lo: Fraction, hi: Fraction, segments=intervals) -> float:
            return float(sum(value * max(0, min(hi, b) - max(lo, a)) for value, a, b in segments) / fraction)

        lower_quantile = next(value for value, edge in zip(sorted_values, edges[1:], strict=True) if edge >= fraction)
        upper_quantile = next(value for value, edge in zip(sorted_values, edges[1:], strict=True) if edge >= 1 - fraction)
        expected = (lower_quantile, integral(Fraction(0), fraction), upper_quantile, integral(1 - fraction, Fraction(1)))
        assert empirical_tail_risk(np.array(values)) == pytest.approx(expected)


def test_walk_forward_fit_is_invariant_to_embargo_and_evaluation_outcomes() -> None:
    rng = np.random.default_rng(2027)
    for _ in range(40):
        initial = rng.normal(3.0, 2.0, 15)
        initial[rng.random(len(initial)) < .4] = np.nan
        initial[-1] = 7
        fits: list[list[float]] = []

        class Spy:
            def fit(self, y, fitted_windows=fits):
                fitted_windows.append(y.tolist())

            def predict(self, n):
                return np.arange(n, dtype=float)

        last = None
        expected = []
        for value in initial:
            if math.isfinite(value):
                last = value
            if last is not None:
                expected.append(last)
        for suffix in (np.ones(5), np.array([1e5, -1e5, np.nan, 50, 90])):
            report = BacktestingEngine().walk_forward_forecast(
                np.r_[initial, suffix], Spy, initial_train_size=15, horizon=3, gap=2,
            )
            assert report["n_scored_origins"] == 1
        assert fits == [expected, expected]
