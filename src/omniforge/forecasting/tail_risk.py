"""Upper-tail peaks-over-threshold modeling with generalized Pareto excesses."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import genpareto

from omniforge.core.exceptions import DataValidationError, ForecastingError
from omniforge.evaluation._inference_inputs import numeric_array


def _finite(value: float, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise DataValidationError(f"{name} must be a finite real number.")
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise DataValidationError(f"{name} must be representable as a finite real number.") from exc
    if not math.isfinite(result):
        raise DataValidationError(f"{name} must be a finite real number.")
    return result


@dataclass(frozen=True, slots=True)
class GpdPotDiagnostics:
    mean_excess: float
    empirical_excess_quantiles: tuple[float, ...]
    fitted_excess_quantiles: tuple[float, ...]
    quantile_probabilities: tuple[float, ...]
    fitted_cdf_distance: float


@dataclass(frozen=True, slots=True)
class GpdPotFit:
    threshold: float
    shape: float
    scale: float
    observations: int
    exceedances: int
    diagnostics: GpdPotDiagnostics

    @property
    def exceedance_rate(self) -> float:
        return self.exceedances / self.observations

    def survival_probability(self, level: float) -> float:
        """Estimate the unconditional probability of strictly exceeding level."""
        target = _finite(level, "POT target level")
        if target < self.threshold:
            raise DataValidationError("POT does not estimate probabilities below the fitted threshold.")
        excess = (target - self.threshold) / self.scale
        if not math.isfinite(excess):
            # Divide before subtracting if the difference overflowed in raw units.
            excess = target / self.scale - self.threshold / self.scale
        probability = float(genpareto.sf(excess, c=self.shape)) * self.exceedance_rate
        if not math.isfinite(probability):
            raise ForecastingError("POT exceedance probability is not representable.")
        return probability

    def level_for_exceedance_probability(self, probability: float) -> float:
        """Upper-tail quantile using an unconditional exceedance probability."""
        p = _finite(probability, "POT exceedance probability")
        if not 0 < p <= self.exceedance_rate:
            raise DataValidationError(
                "POT exceedance probability must be positive and no greater than the fitted exceedance rate."
            )
        # Use separate logarithms for extreme probabilities; close to the
        # threshold, their ratio avoids cancellation of nearly equal logs.
        rate = self.exceedance_rate
        log_ratio = math.log(rate) - math.log(p) if p < rate / 2 else math.log1p((rate - p) / p)
        try:
            excess = self.scale * (log_ratio if self.shape == 0 else math.expm1(self.shape * log_ratio) / self.shape)
            level = self.threshold + excess
        except OverflowError as exc:
            raise ForecastingError("POT return level exceeds the supported numeric range.") from exc
        if not math.isfinite(level):
            raise ForecastingError("POT return level exceeds the supported numeric range.")
        return level

    def return_level(self, periods: float) -> float:
        """Level exceeded on average once per this many observations, not years."""
        period = _finite(periods, "POT return period")
        if period <= 1:
            raise DataValidationError("POT return period must exceed one observation.")
        return self.level_for_exceedance_probability(1 / period)


def _fit(values: NDArray[np.float64], threshold: float, minimum: int) -> GpdPotFit:
    with np.errstate(over="ignore", invalid="ignore"):
        excess = np.sort(values[values > threshold] - threshold)
    count = len(excess)
    if count < minimum or count == len(values):
        raise DataValidationError(
            "POT requires enough strict exceedances and at least one value at or below the threshold."
        )
    if not np.isfinite(excess).all() or excess[0] >= excess[-1]:
        raise DataValidationError(
            "POT exceedances must vary and be representable; rescale the observations if necessary."
        )
    units = float(excess[-1])
    z = excess / units
    if z[0] <= 0:
        raise DataValidationError("POT exceedances lost precision when scaled for fitting.")
    try:
        shape, _, scaled_scale = map(float, genpareto.fit(z, floc=0))
    except (ValueError, RuntimeError, FloatingPointError) as exc:
        raise ForecastingError("POT generalized Pareto likelihood fit failed.") from exc
    scale = scaled_scale * units
    if (
        not math.isfinite(shape)
        or shape <= -0.5
        or not 0 < scale < math.inf
        or (shape < 0 and scaled_scale + shape <= 0)
    ):
        raise ForecastingError(
            "POT fit is outside the regular GPD likelihood regime or violates support.",
            suggestions=["Check threshold sensitivity or use a method designed for very short bounded tails."],
        )
    fitted_cdf = genpareto.cdf(z, c=shape, scale=scaled_scale)
    empirical_right = np.arange(1, count + 1) / count
    empirical_left = np.arange(count) / count
    distance = float(max(np.max(empirical_right - fitted_cdf), np.max(fitted_cdf - empirical_left)))
    q = (0.5, 0.75, 0.9, 0.95, 0.99)
    fitted_q = genpareto.ppf(q, c=shape, scale=scaled_scale) * units
    empirical_q = np.quantile(z, q) * units
    if not math.isfinite(distance) or not np.isfinite(fitted_q).all() or not np.isfinite(empirical_q).all():
        raise ForecastingError("POT fit produced nonfinite threshold diagnostics.")
    return GpdPotFit(
        threshold,
        shape,
        scale,
        len(values),
        count,
        GpdPotDiagnostics(
            float(z.mean()) * units, tuple(map(float, empirical_q)), tuple(map(float, fitted_q)), q, distance
        ),
    )


def _minimum_exceedances(value: int) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)) or value < 20:
        raise DataValidationError("POT minimum exceedance count must be an integer of at least twenty.")
    return int(value)


def fit_gpd_pot(values: ArrayLike, *, threshold: float, minimum_exceedances: int = 40) -> GpdPotFit:
    """Fit the upper tail to strict excesses above an externally chosen threshold.

    Uses fixed-location GPD maximum likelihood and empirically estimates the
    exceedance rate. Treat observations as IID (or supplied declustered data
    with the corresponding observation scale). Fits at shape <= -0.5 are not
    supported. Diagnostics are descriptive: fitted-CDF distance is not a KS
    p-value. Return levels are point estimates and may involve extrapolation.
    """
    minimum = _minimum_exceedances(minimum_exceedances)
    x = numeric_array(values, dimensions=(1,), minimum_rows=minimum + 1)
    return _fit(x, _finite(threshold, "POT threshold"), minimum)


def gpd_threshold_sensitivity(
    values: ArrayLike,
    *,
    thresholds: ArrayLike,
    minimum_exceedances: int = 40,
) -> tuple[GpdPotFit, ...]:
    """Refit a prespecified ascending threshold grid without selecting a winner.

    Inspect mean residual life and compare shape and threshold-adjusted scale.
    A threshold with insufficient data or invalid support fails explicitly.
    """
    minimum = _minimum_exceedances(minimum_exceedances)
    x = numeric_array(values, dimensions=(1,), minimum_rows=minimum + 1)
    grid = numeric_array(thresholds, dimensions=(1,), minimum_rows=2)
    if len(grid) > 100 or np.any(grid[1:] <= grid[:-1]):
        raise DataValidationError("POT threshold sensitivity requires 2 to 100 strictly ascending thresholds.")
    return tuple(_fit(x, float(t), minimum) for t in grid)
