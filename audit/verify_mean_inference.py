"""Compare an installed OmniForge wheel with statsmodels' TOST implementations.

Run in the forecasting-enabled verification environment. This compares all
three p-values for each case, not only the binary equivalence conclusion.
"""

from __future__ import annotations

import numpy as np
from numpy.testing import assert_allclose
from statsmodels.stats.weightstats import ttost_ind, ttost_paired

from omniforge.evaluation import tost_equivalence
from omniforge.evaluation.mean_inference import Design


def main() -> None:
    rng = np.random.default_rng(615531)
    designs: tuple[Design, ...] = ("independent", "paired")
    for _ in range(200):
        n, m = rng.integers(4, 100, size=2).tolist()
        first = rng.normal(0.2, 2.1, size=n)
        for design in designs:
            second = rng.normal(0.0, 0.6, size=m if design == "independent" else n)
            low, high = -rng.uniform(0.02, 2), rng.uniform(0.02, 2)
            result = tost_equivalence(first, second, lower_margin=low, upper_margin=high, design=design)
            if design == "independent":
                overall, lower, upper = ttost_ind(first, second, low, high, usevar="unequal")
            else:
                overall, lower, upper = ttost_paired(first, second, low, high)
            assert_allclose(
                (result.p_value, result.p_lower, result.p_upper),
                (overall, lower[1], upper[1]),
                rtol=1e-12,
                atol=1e-15,
            )
            assert result.equivalent == bool(overall < result.alpha)
    print("400 statsmodels TOST parity cases verified (200 Welch, 200 paired).")


if __name__ == "__main__":
    main()
