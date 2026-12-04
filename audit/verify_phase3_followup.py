"""Independent categorical and timestamped backtest checks for a built wheel."""

from __future__ import annotations

import math
import random

import pandas as pd

from omniforge.evaluation.backtesting import BacktestingEngine
from omniforge.mlops.drift import DriftDetector


def verify_contingencies() -> None:
    """Use closed-form 2x2 expected counts and the exact df=1 survival function."""
    detector = DriftDetector()
    sparse = supported = 0
    for n_ref in range(5, 26, 4):
        for n_cur in range(5, 30, 4):
            for a in range(1, n_ref, 3):
                c = n_cur // 3
                counts = (a, n_ref - a, c, n_cur - c)
                total = n_ref + n_cur
                expected = tuple(
                    (row * col) / total for row in (n_ref, n_cur) for col in (a + c, total - a - c)
                )
                ref = pd.DataFrame({"category": ["x"] * counts[0] + ["y"] * counts[1]})
                cur = pd.DataFrame({"category": ["x"] * counts[2] + ["y"] * counts[3]})
                feature = detector.detect(ref, cur).features[0]
                assert feature.chi2_min_expected_count == min(expected)
                if min(expected) < 5:
                    sparse += 1
                    assert feature.chi2_p_value is None
                    assert feature.chi2_unavailable_reason == "sparse_expected_counts"
                else:
                    supported += 1
                    statistic = sum(max(0, abs(o - e) - 0.5) ** 2 / e for o, e in zip(counts, expected, strict=True))
                    assert feature.chi2_p_value == round(math.erfc(math.sqrt(statistic / 2)), 6)
                assert feature.psi is not None and feature.js_divergence is not None
    assert sparse and supported
    print(f"Verified {sparse + supported} contingency tables: {sparse} gated, {supported} matched closed form.", flush=True)


def verify_timestamp_permutations() -> None:
    """Rebuild chronological exposures with a date-keyed dictionary as the oracle."""
    rng = random.Random(3953)
    for _ in range(100):
        count = rng.randrange(3, 28)
        dates = pd.date_range("2026-01-01", periods=count, freq="D")
        prices = [rng.randrange(100, 400) for _ in dates]
        exposure_by_date = {date: rng.choice([-1, 0, 1]) for date in dates}
        signal_dates = rng.sample(list(dates), k=len(dates))
        signals = pd.Series([exposure_by_date[date] for date in signal_dates], index=pd.DatetimeIndex(signal_dates))
        labeled = BacktestingEngine.backtest_trading_signals(pd.Series(prices, index=dates), signals)
        ordered = BacktestingEngine.backtest_trading_signals(prices, [exposure_by_date[date] for date in dates])
        assert labeled == ordered
    print("Verified 100 shuffled timestamped paths against chronological positional controls.", flush=True)


if __name__ == "__main__":
    verify_contingencies()
    verify_timestamp_permutations()
