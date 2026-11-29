"""Empirical quantiles and expected shortfall for equally weighted observations."""

from __future__ import annotations

import numpy as np

from omniforge.core.exceptions import EvaluationError


def empirical_tail_risk(values: np.ndarray, tail_mass: float = 0.05) -> tuple[float, float, float, float]:
    """Return the lower cutoff, lower tail mean, upper cutoff, and upper tail mean.

    Cutoffs use the inverse empirical CDF. Each mean includes exactly the
    requested tail mass, with fractional weight at the boundary when needed.
    """
    observed = np.sort(np.asarray(values, dtype=float).ravel())
    observed = observed[np.isfinite(observed)]
    if not observed.size or not 0.0 < tail_mass < 0.5:
        raise EvaluationError("Tail risk requires finite observations and tail mass between zero and one half.")
    mass = tail_mass * observed.size
    whole = int(np.floor(mass))
    fractional = mass - whole

    def tail_mean(ordered: np.ndarray) -> float:
        return float(np.sum(ordered[:whole] / mass) + (fractional / mass) * ordered[whole])

    lower, upper = np.quantile(observed, [tail_mass, 1.0 - tail_mass], method="inverted_cdf")
    return float(lower), tail_mean(observed), float(upper), tail_mean(observed[::-1])
