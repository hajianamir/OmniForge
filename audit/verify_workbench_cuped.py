"""Run separate A/A calibration and an optional complete 10,000-unit ledger probe."""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

import numpy as np

from omniforge.experiments import ExperimentDesign, ExperimentLedger
from omniforge.experiments.cuped import CupedObservation, CupedRegistration, HistoricalPair, compute_cuped
from omniforge.experiments.ledger import ExperimentConflictError

DESIGN = ExperimentDesign("cuped-audit", (("first", 1), ("second", 1)))
KEY = b"disposable-cuped-independent-probe-key"
CUTOFF = datetime(2024, 1, 1, tzinfo=UTC)
ARMS = ("first", "second")


def ref(i: int) -> str:
    return str(UUID(int=i, version=4))


def historical_fit(rng: np.random.Generator) -> CupedRegistration:
    x = rng.integers(0, 2, 2000)
    y = rng.random(len(x)) < 0.15 + 0.7 * x
    return CupedRegistration("historical predictor", CUTOFF, 160, 0.95,
                             tuple(HistoricalPair(ref(i), int(a), int(b)) for i, (a, b) in enumerate(zip(x, y, strict=True))))


def calibrate() -> None:
    rng = np.random.default_rng(74021)
    setup = historical_fit(rng)
    plan, tokens = setup.freeze(DESIGN, KEY)
    # For binary X, OLS slope equals the difference in historical stratum means.
    zero = [r.outcome for r in setup.rows if r.covariate == 0]
    one = [r.outcome for r in setup.rows if r.covariate == 1]
    np.testing.assert_allclose(plan.coefficient, np.mean(one) - np.mean(zero), rtol=1e-14)
    captured = CUTOFF + timedelta(days=1)
    assigned = captured + timedelta(minutes=1)
    raw: list[float] = []
    adjusted: list[float] = []
    misses = 0
    repetitions = 400
    for _ in range(repetitions):
        # Both arms have the same marginal success probability 0.5. The fixed
        # slope should change precision, not the population contrast.
        x = rng.integers(0, 2, plan.target_assignments)
        y = rng.random(len(x)) < 0.15 + 0.7 * x
        rows = tuple(CupedObservation(ref(3000+i), ARMS[i >= 70], int(b), int(a), captured, assigned)
                     for i, (a, b) in enumerate(zip(x, y, strict=True)))
        result = compute_cuped(plan, frozenset(tokens), rows, ARMS)
        raw.append(result.raw_difference)
        adjusted.append(result.adjusted_difference)
        lower, upper = result.confidence_interval
        misses += int(not lower <= 0 <= upper)
    variance_ratio = float(np.var(adjusted) / np.var(raw))
    assert 0.38 < variance_ratio < 0.65, variance_ratio
    assert abs(float(np.mean(adjusted))) < 0.012
    assert 0.02 < misses / repetitions < 0.09, misses
    print(f"{repetitions} null trials: {misses} interval misses; adjusted/raw contrast variance {variance_ratio:.4f}")


def ledger_cap() -> None:
    setup = replace(historical_fit(np.random.default_rng(2026)), target_assignments=10_000)
    with TemporaryDirectory() as workspace:
        ledger = ExperimentLedger(Path(workspace) / "cap.sqlite3", DESIGN, key=KEY, cuped=setup)
        contenders = [ref(i) for i in range(3000, 13001)]
        ledger.capture_covariate(contenders[-1], 8.0)
        for i, unit in enumerate(contenders[:-1]):
            ledger.capture_covariate(unit, i % 517)
            ledger.assign(unit)
            if i:
                ledger.record_outcome(unit, i % 2)
        open_snapshot = ledger.cuped_snapshot()
        assert open_snapshot and (open_snapshot.assigned, open_snapshot.observed, open_snapshot.rows) == (10_000, 9999, ())
        try:
            ledger.assign(contenders[-1])
        except ExperimentConflictError as exc:
            assert "closed" in exc.message
        else:
            raise AssertionError("10,001st assignment accepted")
        ledger.record_outcome(contenders[0], 0)
        final = ledger.cuped_snapshot()
        assert final and len(final.rows) == 10_000
        contrast = compute_cuped(final.plan, final.reference_tokens, final.rows, ARMS)
        assert contrast.first_size + contrast.second_size == 10_000
        print("2,000 historical pairs, 10,000 complete assigned units, 10,001st assignment rejected")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger-cap", action="store_true", help="also write/read a full-size local ledger")
    arguments = parser.parse_args()
    calibrate()
    if arguments.ledger_cap:
        ledger_cap()
