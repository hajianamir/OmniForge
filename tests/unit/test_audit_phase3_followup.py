"""Independent controls for evidence boundaries exposed by the first Phase 3 wheel."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pandas as pd
import pytest

from omniforge.core.carbon import CarbonTracker
from omniforge.core.exceptions import EvaluationError
from omniforge.core.types import DriftStatus
from omniforge.evaluation.backtesting import BacktestingEngine
from omniforge.mlops.drift import DriftDetector


def test_categorical_drift_keeps_numeric_and_text_category_identities_distinct() -> None:
    # Distinct support, even though both values would print as "1".
    reference = pd.DataFrame({"code": pd.Categorical([1] * 18, categories=[1, "1", "unused"])})
    current = pd.DataFrame({"code": pd.Categorical(["1"] * 18, categories=["1", 1, "unused"])})
    feature = DriftDetector().detect(reference, current).features[0]
    assert feature.js_divergence == 1.0
    assert feature.status == DriftStatus.CRITICAL
    assert feature.chi2_p_value is not None and feature.chi2_p_value < 0.001


def test_sparse_contingency_retains_descriptive_drift_but_has_no_chi_square_evidence() -> None:
    reference = pd.DataFrame({"code": ["a"] * 8 + ["b"] * 2})
    current = pd.DataFrame({"code": ["a"] * 4 + ["b"] * 6})
    feature = DriftDetector().detect(reference, current).features[0]
    assert feature.status == DriftStatus.CRITICAL  # effect size, not an asymptotic p-value
    assert feature.psi == round(0.4 * math.log(6.0), 6)
    assert feature.chi2_p_value is None
    assert feature.chi2_unavailable_reason == "sparse_expected_counts"
    assert feature.chi2_min_expected_count == 4.0


def test_supported_two_by_two_uses_yates_and_survival_probability() -> None:
    reference = pd.DataFrame({"code": ["a"] * 15 + ["b"] * 5})
    current = pd.DataFrame({"code": ["a"] * 5 + ["b"] * 15})
    feature = DriftDetector().detect(reference, current).features[0]
    # For four expected counts of 10, sum ((|15-10|-0.5)^2 / 10) = 8.1.
    assert feature.chi2_p_value == round(math.erfc(math.sqrt(8.1 / 2)), 6)
    assert feature.chi2_unavailable_reason is None
    assert feature.chi2_min_expected_count == 10.0


def test_trading_compounds_exposure_by_timestamp_not_signal_storage_order() -> None:
    index = pd.date_range("2026-11-01", periods=4, freq="D")
    prices = pd.Series([100, 200, 150, 300], index=index)
    signals = pd.Series([1, 0, -1, 0], index=index).iloc[[3, 2, 1, 0]]
    result = BacktestingEngine.backtest_trading_signals(prices, signals, transaction_cost_bps=0, slippage_bps=0)
    assert result["cumulative_return"] == -1.0
    assert result["ruined_at_period"] == 3
    assert result["buy_and_hold_return"] == 2.0


@pytest.mark.parametrize("case", ["foreign", "duplicate", "unsorted_prices", "matrix"])
def test_trading_rejects_invalid_observation_axes(case: str) -> None:
    index = pd.date_range("2026-11-01", periods=4, freq="D")
    prices = pd.Series([100, 200, 150, 300], index=index)
    signals = pd.Series([1, 0, -1, 0], index=index)
    if case == "foreign":
        signals.index = index + pd.Timedelta(days=1)
    elif case == "duplicate":
        signals.index = index[[0, 1, 1, 3]]
    elif case == "unsorted_prices":
        prices = prices.iloc[[0, 2, 1, 3]]
    with pytest.raises(EvaluationError, match="identities|chronological|one-dimensional"):
        if case == "matrix":
            BacktestingEngine.backtest_trading_signals(prices.to_numpy().reshape(2, 2), signals.to_numpy())
        else:
            BacktestingEngine.backtest_trading_signals(prices, signals)


@pytest.mark.parametrize(("energy", "emissions", "fallback"), [
    (0.025, None, "invalid_codecarbon_emissions"),
    (0.025, float("nan"), "invalid_codecarbon_emissions"),
    (None, 2.5, "invalid_codecarbon_energy"),
])
def test_partial_carbon_backend_retains_one_coherent_energy_emissions_pair(
    energy: float | None, emissions: float | None, fallback: str,
) -> None:
    tracker = CarbonTracker(grid_intensity_g_per_kwh=125, grid_intensity_reference="test fixture", grid_intensity_reference_year=2023)
    tracker.start()
    tracker._cc_tracker = SimpleNamespace(stop=lambda: emissions, final_emissions_data=SimpleNamespace(energy_consumed=energy))
    report = tracker.stop()
    assert report.metadata["codecarbon_fallback_reason"] == fallback
    assert report.metadata["grid_intensity_provenance"]["applied_to_emissions"] is True
    assert report.metadata["grid_intensity_provenance"]["reference_year"] == 2023
    assert report.emissions_g_co2eq == pytest.approx(report.energy_kwh * 125, abs=1e-6)
    if energy is not None:
        assert report.energy_kwh == energy
        assert report.metadata["energy_source"] == "codecarbon"
    else:
        assert report.metadata["energy_source"] == "modeled_estimate"
        assert report.emissions_kg_co2eq != emissions


def test_categorical_drift_unsupported_values_report_unavailable() -> None:
    raw = pd.DataFrame({"codes": [["a"], ["b"]] * 5})
    feature = DriftDetector().detect(raw, raw).features[0]
    assert feature.status == DriftStatus.UNKNOWN
    assert feature.unavailable_reason == "unsupported_category_values"
    assert feature.psi is feature.js_divergence is None
    assert feature.reference_coverage is not None and feature.reference_coverage.observed == 10


def test_trading_rejects_missing_timestamp_even_if_both_inputs_agree() -> None:
    times = pd.DatetimeIndex([pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-02"), pd.NaT])
    with pytest.raises(EvaluationError, match="nonmissing"):
        BacktestingEngine.backtest_trading_signals(pd.Series([100, 102, 100], index=times), pd.Series([1, 1, 1], index=times))


def test_trading_matches_multiindex_identities_regardless_of_level_names() -> None:
    keys = pd.MultiIndex.from_tuples([("X", 1), ("X", 2), ("X", 3)], names=["label", "label"])
    prices = pd.Series([100, 108, 112], index=keys)
    signals = pd.Series([1, 1, 0], index=keys).iloc[::-1]
    result = BacktestingEngine.backtest_trading_signals(prices, signals, transaction_cost_bps=0, slippage_bps=0)
    assert result["cumulative_return"] == result["buy_and_hold_return"] == 0.12
