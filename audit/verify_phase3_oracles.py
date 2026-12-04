"""Verify a wheel with independent Decimal and permutation oracles.

Run with the installed package on PYTHONPATH, not the checkout's src directory.
The pytest evidence suite also checks exact tail mass and temporal fit scope.
"""

from __future__ import annotations

import random
from decimal import Decimal, localcontext

import numpy as np
import pandas as pd

from omniforge.evaluation.backtesting import BacktestingEngine
from omniforge.evaluation.metrics import MetricsEvaluator


def verify_trading(rng: random.Random) -> None:
    ruined_paths = 0
    with localcontext() as context:
        context.prec = 50
        for _ in range(150):
            count = rng.randrange(3, 31)
            prices = [rng.randrange(10, 500) for _ in range(count)]
            signals = [rng.choice([-1, 0, 1]) for _ in prices]
            cost_bps = rng.randrange(0, 250)
            balance = peak = Decimal(1)
            max_drawdown = Decimal(0)
            previous = streak = duration = 0
            ruin_period = None
            periods = zip(prices[:-1], prices[1:], signals[:-1], strict=True)
            for period, (before, after, position) in enumerate(periods, 1):
                if balance:
                    net_pnl = (
                        Decimal(position) * (Decimal(after) / before - 1)
                        - Decimal(abs(position - previous) * cost_bps) / 10_000
                    )
                    balance *= max(Decimal(0), 1 + net_pnl)
                    if not balance:
                        ruin_period = period
                peak = max(peak, balance)
                max_drawdown = min(max_drawdown, balance / peak - 1)
                streak = streak + 1 if balance < peak else 0
                duration = max(streak, duration)
                previous = position

            result = BacktestingEngine.backtest_trading_signals(
                np.asarray(prices), np.asarray(signals), transaction_cost_bps=cost_bps,
                slippage_bps=0, periods_per_year=count - 1,
            )
            assert result["cumulative_return"] == result["cagr"] == round(float(balance - 1), 6)
            assert result["buy_and_hold_return"] == round(float(Decimal(prices[-1]) / Decimal(prices[0]) - 1), 6)
            assert result["max_drawdown"] == round(float(max_drawdown), 6)
            assert result["max_drawdown_duration_periods"] == duration
            assert result["ruined_at_period"] == ruin_period
            ruined_paths += ruin_period is not None

    assert ruined_paths > 0
    print(f"150 Decimal wealth paths checked, including {ruined_paths} cases of insolvency", flush=True)


def verify_classification(rng: random.Random) -> None:
    for case in range(100):
        labels = pd.Index(rng.sample(range(1000), 12))
        truth = pd.Series([0, 1] * 6, index=labels)
        pred = pd.Series([1 - y if rng.randrange(4) == 0 else y for y in truth], index=labels)
        proba = pd.DataFrame({0: 1 - pred, 1: pred}, index=labels)
        ordered = MetricsEvaluator.classification_metrics(truth, pred, proba)
        permuted = MetricsEvaluator.classification_metrics(
            truth, pred.sample(frac=1, random_state=case),
            proba[[1, 0]].sample(frac=1, random_state=100 + case),
        )
        assert ordered == permuted
    print("100 independent row and class permutations retained identical metrics", flush=True)


if __name__ == "__main__":
    generator = random.Random(6123)
    verify_trading(generator)
    verify_classification(generator)
