"""Additional Phase 2 checks to run against an installed OmniForge wheel.

The panel case is optional and reads a local copy of the public dataset; the
script does not fetch data or install dependencies.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

from omniforge.causal import linear_mediation, synthetic_did
from omniforge.core.exceptions import DataValidationError
from omniforge.mlops import BayesianOnlineChangepoint, pelt_mean

_SEED = 260112
_PROP99_GIT_BLOB = "4ff21c81016d1feaa117d3b863eb8c44cd9b2c07"


def _segment_cost(total: list[int], square: list[int], start: int, stop: int) -> Fraction:
    return Fraction(square[stop] - square[start]) - Fraction((total[stop] - total[start]) ** 2, stop - start)


def _offline_audit(rng: np.random.Generator) -> None:
    for _ in range(500):
        n = int(rng.integers(9, 42))
        minimum = int(rng.integers(1, n + 1))
        penalty = int(rng.integers(1, 76))
        y = list(map(int, rng.integers(-14, 15, n)))
        sum_ = list(itertools.accumulate(y, initial=0))
        sum_sq = list(itertools.accumulate((v * v for v in y), initial=0))

        best = {0: Fraction(-penalty)}
        for stop in range(minimum, n + 1):
            best[stop] = min(
                score + _segment_cost(sum_, sum_sq, start, stop) + penalty
                for start, score in best.items()
                if stop - start >= minimum
            )
        fit = pelt_mean(y, penalty=penalty, min_segment_size=minimum)
        chosen = sum(
            _segment_cost(sum_, sum_sq, a, b) for a, b in itertools.pairwise((0, *fit.changepoints, n))
        ) + penalty * len(fit.changepoints)
        if chosen != best[n] or not math.isclose(fit.objective, float(best[n]), rel_tol=0.0, abs_tol=2e-12):
            raise AssertionError(f"off-line objective mismatch: {chosen} != {best[n]}")
    print("PELT: 500/500 exact rational non-pruned DP comparisons passed.")


def _online_audit(rng: np.random.Generator) -> None:
    hazard = 0.005
    detector = BayesianOnlineChangepoint(hazard=hazard)
    for n, x in enumerate(rng.normal(size=4096), 1):
        state = detector.update(float(x))
        if (
            len(state.posterior) != n + 1
            or abs(math.fsum(state.posterior) - 1) > 1e-12
            or not math.isclose(state.posterior[0], hazard, rel_tol=1e-14)
        ):
            raise AssertionError(f"invalid posterior at step {n}")
    try:
        detector.update(0.0)
    except DataValidationError:
        if detector.snapshot() != state:
            raise AssertionError("invalid update changed the online posterior") from None
    else:
        raise AssertionError("BOCPD silently exceeded its configured cap")
    print("BOCPD: normalized full support through 4,096 observations; limit left state unchanged.")


def _mediation_audit(rng: np.random.Generator) -> None:
    coverage = np.zeros(3, dtype=int)
    for _ in range(240):
        n = 400
        c = rng.normal(size=n)
        a = rng.binomial(1, 0.15 + 0.7 / (1 + np.exp(-c)))
        m = 0.6 + 1.1 * a + 0.5 * c + rng.normal(size=n) * (0.8 + 0.3 * a)
        y = 3 * a + 2 * m + 0.75 * a * m + 0.1 * c + rng.normal(size=n) * (1 + a)
        fit = linear_mediation(a, m, y, covariates=c)
        direct, indirect = 3 + 0.75 * 0.6, (2 + 0.75) * 1.1
        for j, (estimate, truth) in enumerate(
            zip(
                (fit.natural_direct, fit.natural_indirect, fit.total),
                (direct, indirect, direct + indirect),
                strict=True,
            )
        ):
            coverage[j] += estimate.confidence_interval[0] <= truth <= estimate.confidence_interval[1]
    if not np.all((coverage >= 214) & (coverage <= 238)):
        raise AssertionError(f"mediation coverage outside the simulation smoke envelope: {coverage}")
    print(f"Mediation: 95% interval coverage (NDE, NIE, total) out of 240 IID fixtures: {coverage.tolist()}.")


def _prop99_audit(csv: Path) -> None:
    raw = csv.read_bytes()
    git_blob = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw, usedforsecurity=False).hexdigest()
    if git_blob != _PROP99_GIT_BLOB:
        raise AssertionError("Proposition 99 fixture does not match the pinned upstream Git blob")
    long = pd.read_csv(csv, sep=";")
    panel = long.pivot(index="State", columns="Year", values="PacksPerCapita")
    fit = synthetic_did(
        panel, treated_units=(panel.index.get_loc("California"),), treatment_start=panel.columns.get_loc(1989)
    )
    if panel.shape != (39, 31) or not math.isclose(fit.att, -15.60383, rel_tol=0, abs_tol=0.005):
        raise AssertionError(f"SDID does not agree with the published Prop. 99 estimate: {fit.att:.6f}")
    print(f"SDID: Prop. 99 ATT {fit.att:.6f} is within 0.005 of reference −15.60383.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prop99", type=Path, help="optional public Proposition 99 CSV from synth-inference/synthdid")
    args = parser.parse_args()
    rng = np.random.default_rng(_SEED)
    _offline_audit(rng)
    _online_audit(rng)
    _mediation_audit(rng)
    if args.prop99 is not None:
        _prop99_audit(args.prop99)


if __name__ == "__main__":
    main()
