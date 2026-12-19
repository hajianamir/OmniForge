"""Walk-Forward Time-Series (with Embargo Gap & Causal Imputation) & Trading Strategy Backtesting Engine."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from omniforge.core.exceptions import EvaluationError
from omniforge.evaluation.metrics import MetricsEvaluator


class BacktestingEngine:
    """Expanding and rolling-window walk-forward backtesting for forecasting and financial strategies."""

    def walk_forward_forecast(
        self,
        series: pd.Series | np.ndarray,
        forecaster_factory: Callable[[], Any],
        *,
        initial_train_size: int = 60,
        horizon: int = 7,
        step_size: int = 7,
        gap: int = 0,
        window_type: str = "expanding",
    ) -> dict[str, Any]:
        """Use only pre-cutoff values to fill internal training gaps, never evaluation outcomes."""
        if window_type not in {"rolling", "expanding"}:
            raise EvaluationError("Walk-forward window_type must be rolling or expanding.")
        positive_sizes = all(isinstance(n, (int, np.integer)) and not isinstance(n, bool) and n >= 1
                             for n in (initial_train_size, horizon, step_size))
        nonnegative_gap = isinstance(gap, (int, np.integer)) and not isinstance(gap, bool) and gap >= 0
        if not positive_sizes or not nonnegative_gap:
            raise EvaluationError("Walk-forward training size, horizon and step must be positive integers; gap must be nonnegative.")
        raw = pd.to_numeric(pd.Series(series), errors="coerce").replace([np.inf, -np.inf], np.nan)
        gap_n = int(gap)
        if len(raw) < initial_train_size + gap_n + horizon:
            raise EvaluationError(
                f"Series length ({len(raw)}) insufficient for initial_train_size ({initial_train_size}) + gap ({gap_n}) + horizon ({horizon})."
            )

        folds: list[dict[str, Any]] = []
        all_actuals: list[float] = []
        all_preds: list[float] = []
        cursor = initial_train_size

        while cursor + gap_n + horizon <= len(raw):
            start_idx = 0 if window_type == "expanding" else max(0, cursor - initial_train_size)
            tr_raw = raw.iloc[start_idx:cursor]
            te_raw = raw.iloc[cursor + gap_n : cursor + gap_n + horizon]
            observed_train = np.flatnonzero(tr_raw.notna().to_numpy())
            if not len(observed_train):
                cursor += step_size
                continue
            leading = int(observed_train[0])
            train_y = tr_raw.iloc[leading:].ffill().to_numpy(dtype=float)
            # Keep NaN actuals as-is — do not forward-fill test targets. Missing actuals
            # must not be scored (otherwise rmse/mae/smape/mase would be falsely 0.0).
            test_y = te_raw.to_numpy(dtype=float)

            model = forecaster_factory()
            model.fit(train_y)
            requested = horizon + gap_n
            fc = model.predict(requested)
            lo, hi = None, None
            if isinstance(fc, pd.DataFrame):
                if not fc.columns.is_unique or "yhat" not in fc:
                    raise EvaluationError("Forecast frames require a unique yhat column.")
                points = fc["yhat"].to_numpy(dtype=float)
                if "yhat_lower" in fc and "yhat_upper" in fc:
                    lo = fc["yhat_lower"].to_numpy(dtype=float)[gap_n:]
                    hi = fc["yhat_upper"].to_numpy(dtype=float)[gap_n:]
            else:
                points = np.asarray(fc, dtype=float)
                if points.ndim == 2 and points.shape[1] == 1:
                    points = points[:, 0]
            if points.shape != (requested,):
                raise EvaluationError("The forecaster must emit one prediction per horizon and embargo period.")
            yhat = points[gap_n:]
            # The scored cohort excludes unknown actuals. The MASE denominator
            # uses only originally observed pairs at consecutive positions.
            valid_mask = np.isfinite(test_y)
            if valid_mask.any():
                test_y_valid = test_y[valid_mask]
                yhat_valid = yhat[valid_mask]
                lo_valid = lo[valid_mask] if lo is not None else None
                hi_valid = hi[valid_mask] if hi is not None else None
                m = MetricsEvaluator.forecasting_metrics(
                    test_y_valid, yhat_valid, y_train=tr_raw.to_numpy(dtype=float), y_lower=lo_valid, y_upper=hi_valid
                )
            else:
                m = {"rmse": float("nan"), "mae": float("nan"), "smape": float("nan"), "mase": float("nan")}
            folds.append({
                "cutoff_index": cursor, "train_start_index": start_idx + leading, "train_size": len(train_y),
                "training_observed": len(observed_train), "training_forward_filled": len(train_y) - len(observed_train),
                "evaluation_observed": int(valid_mask.sum()), "gap": gap_n, **m,
            })
            all_actuals.extend(test_y[valid_mask].tolist())
            all_preds.extend(yhat[valid_mask].tolist())
            cursor += step_size

        if not folds:
            raise EvaluationError("No valid walk-forward folds could be evaluated (all training windows were empty/NaN).")
        overall = (
            MetricsEvaluator.forecasting_metrics(np.asarray(all_actuals), np.asarray(all_preds))
            if all_actuals else dict.fromkeys(("rmse", "mae", "smape"), float("nan"))
        )
        fold_summary: dict[str, float] = {}
        for metric_key in ("rmse", "mae", "smape", "mase", "interval_coverage"):
            vals = [float(f[metric_key]) for f in folds if metric_key in f and np.isfinite(float(f[metric_key]))]
            if vals:
                fold_summary[f"{metric_key}_mean"] = round(float(np.mean(vals)), 6)
                fold_summary[f"{metric_key}_std"] = round(float(np.std(vals, ddof=1 if len(vals) > 1 else 0)), 6)

        return {
            "window_type": window_type,
            "horizon": horizon,
            "gap": gap_n,
            "n_origins": len(folds),
            "n_scored_origins": sum(row["evaluation_observed"] > 0 for row in folds),
            "causal_imputation_verified": True,
            "causal_imputation_policy": "trim_leading_then_forward_fill_within_training_window",
            "causal_verification_scope": "engine_preprocessing_only",
            "overall_metrics": overall,
            "fold_summary": fold_summary,
            "fold_metrics": folds,
        }

    @staticmethod
    def backtest_trading_signals(
        prices: pd.Series | np.ndarray,
        signals: pd.Series | np.ndarray,
        *,
        transaction_cost_bps: float = 5.0,
        slippage_bps: float = 2.0,
        risk_free_rate_annual: float = 0.0,
        periods_per_year: int = 252,
        n_trials: int = 1,
    ) -> dict[str, Any]:
        """Backtest lagged exposure with turnover costs and absorbing limited-liability ruin.

        Signals are supplied by the caller; their construction is not audited.
        If both inputs are Series, their observation identities must agree and
        exposures are aligned to the price order. A timestamped price axis must
        already be chronological. Arrays are positional. Once equity is exhausted,
        exposure and turnover stop and no new capital is assumed.
        """
        for series in (prices, signals):
            if isinstance(series, pd.Series):
                index = series.index
                if isinstance(index, pd.MultiIndex):
                    missing_identity = any((codes < 0).any() for codes in index.codes)
                else:
                    missing_identity = index.hasnans
                if not index.is_unique or missing_identity:
                    raise EvaluationError("Trading observation identities must be unique and nonmissing.")
        if isinstance(prices, pd.Series):
            if isinstance(prices.index, (pd.DatetimeIndex, pd.PeriodIndex, pd.TimedeltaIndex)) and not prices.index.is_monotonic_increasing:
                raise EvaluationError("Timestamped prices must be in chronological order.")
            if isinstance(signals, pd.Series):
                positions = signals.index.get_indexer(prices.index)
                if len(prices) != len(signals) or (positions < 0).any():
                    raise EvaluationError("Trading signal and price observation identities must match exactly.")
                signals = signals.iloc[positions]
        p = np.asarray(prices, dtype=float)
        sig = np.asarray(signals, dtype=float)
        if p.ndim != 1 or sig.ndim != 1:
            raise EvaluationError("Trading prices and signals must be one-dimensional.")
        if len(p) != len(sig) or len(p) < 3:
            raise EvaluationError("prices and signals must have equal length >= 3.")
        if not np.isfinite(p).all() or (p <= 0).any():
            raise EvaluationError("Trading backtests require finite, strictly positive prices.")
        if not np.isfinite(sig).all() or (np.abs(sig) > 1).any():
            raise EvaluationError("Signals must be finite directional exposures in [-1, 1].")
        if (not np.isfinite([transaction_cost_bps, slippage_bps, risk_free_rate_annual]).all()
                or min(transaction_cost_bps, slippage_bps) < 0 or periods_per_year < 1):
            raise EvaluationError("Supply finite rates, nonnegative trading costs and a positive annualization period.")
        with np.errstate(over="ignore"):
            asset_ratios = p[1:] / p[:-1]
            asset_returns = np.diff(p) / p[:-1]
        if not np.isfinite(asset_returns).all() or not np.isfinite(asset_ratios).all():
            raise EvaluationError("The prices imply returns outside the supported finite range.")
        pos = sig[:-1].copy()  # Exposure at t earns the subsequent t -> t+1 return.
        turnover = np.abs(np.diff(np.concatenate([[0.0], pos])))
        cost = turnover * (transaction_cost_bps / 10_000.0 + slippage_bps / 10_000.0)
        strat_returns = pos * asset_returns - cost
        # For long exposures near total loss, 1+r suffers cancellation; compute
        # the surviving fraction as uninvested capital plus marked-to-market capital.
        near_ruin = strat_returns < -0.5
        growth = 1.0 + strat_returns
        long_near_ruin = near_ruin & (pos >= 0)
        growth[long_near_ruin] = (
            (1.0 - pos[long_near_ruin]) + pos[long_near_ruin] * asset_ratios[long_near_ruin] - cost[long_near_ruin]
        )
        # A strictly positive price can still yield an underflowed ratio.
        pure_long = (pos == 1.0) & (cost == 0.0)
        ruined = np.flatnonzero((growth <= 0.0) & ~pure_long)
        ruined_at = int(ruined[0]) if len(ruined) else None
        if ruined_at is not None:
            strat_returns[ruined_at] = -1.0
            strat_returns[ruined_at + 1 :] = 0.0
            pos[ruined_at + 1 :] = 0.0
            turnover[ruined_at + 1 :] = 0.0
            cost[ruined_at + 1 :] = 0.0
        n_solvent = len(strat_returns) if ruined_at is None else ruined_at
        log_growth = np.full(len(strat_returns), -np.inf)
        solvent = np.arange(len(strat_returns)) < n_solvent
        ordinary = solvent & ~near_ruin
        from_prices = solvent & near_ruin & pure_long
        low_growth = solvent & near_ruin & ~pure_long
        log_growth[ordinary] = np.log1p(strat_returns[ordinary])
        log_growth[low_growth] = np.log(growth[low_growth])
        log_growth[from_prices] = np.diff(np.log(p))[from_prices]
        log_equity = np.r_[0.0, np.cumsum(log_growth)]
        rf_per_period = risk_free_rate_annual / periods_per_year

        end_period = len(strat_returns) if ruined_at is None else ruined_at + 1
        active_returns = strat_returns[:end_period]
        # Return statistics stop at ruin. Drawdown duration retains the observed horizon.
        active_log_equity = log_equity[:end_period + 1]
        fin = MetricsEvaluator.financial_metrics(
            active_returns, periods_per_year=periods_per_year, mar=rf_per_period, _log_equity=active_log_equity,
        )
        dsr_info = MetricsEvaluator.deflated_sharpe_ratio(
            active_returns, benchmark_sr=0.0, n_trials=max(1, int(n_trials)), mar=rf_per_period
        )
        fin["deflated_sharpe_ratio"] = dsr_info["deflated_sharpe_ratio"]
        end, benchmark = float(log_equity[-1]), float(np.log(p[-1]) - np.log(p[0]))
        with np.errstate(over="ignore"):
            cumulative, buy_hold = np.expm1([end, benchmark])
            if end == benchmark:
                excess_return = 0.0
            else:
                larger, smaller = max(end, benchmark), min(end, benchmark)
                excess_return = np.copysign(np.exp(larger + np.log(-np.expm1(smaller - larger))), end - benchmark)
        underwater = log_equity[1:] < np.maximum.accumulate(log_equity)[1:]
        max_dd_duration = 0
        cur_dur = 0
        for flag in underwater:
            cur_dur = (cur_dur + 1) if flag else 0
            max_dd_duration = max(max_dd_duration, cur_dur)

        active_mask = pos != 0
        hit_rate = float(np.mean(strat_returns[active_mask] > 0)) if np.any(active_mask) else 0.0
        gross_profit = float(np.sum(strat_returns[strat_returns > 0]))
        gross_loss = float(np.abs(np.sum(strat_returns[strat_returns < 0])))
        profit_factor = gross_profit / max(gross_loss, 1e-12)
        return {
            **fin,
            "cumulative_return": round(float(cumulative), 6),
            "buy_and_hold_return": round(float(buy_hold), 6),
            "excess_return_vs_buy_and_hold": round(float(excess_return), 6),
            "hit_rate": round(hit_rate, 4),
            "profit_factor": round(min(profit_factor, 999.0), 4),
            "max_drawdown_duration_periods": int(max_dd_duration),
            "avg_turnover": round(float(np.mean(turnover[:end_period])), 4),
            "total_cost_drag": round(float(np.sum(cost)), 6),
            "n_periods": end_period,
            "ruined_at_period": ruined_at + 1 if ruined_at is not None else None,
            "growth_range_exceeded": not bool(np.isfinite([cumulative, buy_hold, excess_return, fin["cagr"]]).all()),
        }
