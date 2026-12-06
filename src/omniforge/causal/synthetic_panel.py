"""Synthetic-control and block-adoption synthetic difference-in-differences."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from itertools import combinations
from numbers import Real
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize

from omniforge.core.exceptions import CausalInferenceError, DataValidationError
from omniforge.evaluation._inference_inputs import numeric_array

SyntheticPanelMethod = Literal["sc", "sdid"]


@dataclass(frozen=True, slots=True)
class SyntheticPanelResult:
    method: SyntheticPanelMethod
    treatment_start: int
    treated_units: tuple[int, ...]
    donor_units: tuple[int, ...]
    donor_weights: tuple[float, ...]
    pre_weights: tuple[float, ...] | None
    observed_path: tuple[float, ...]
    counterfactual_path: tuple[float, ...]
    gap_path: tuple[float, ...]
    att: float
    pre_rmspe: float
    post_rmspe: float
    level_adjustment: float
    unit_penalty: float
    time_penalty: float | None


@dataclass(frozen=True, slots=True)
class SyntheticPanelPlacebos:
    observed: SyntheticPanelResult
    in_space: tuple[SyntheticPanelResult, ...]
    in_time: SyntheticPanelResult | None


def _index(value: int, minimum: int, maximum: int, name: str) -> int:
    if (
        not isinstance(value, (int, np.integer))
        or isinstance(value, (bool, np.bool_))
        or not minimum <= value <= maximum
    ):
        raise DataValidationError(f"{name} must be an integer between {minimum} and {maximum}.")
    return int(value)


def _real(value: float, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise DataValidationError(f"{name} must be a nonnegative finite regularization scale.")
    try:
        result = float(value)
    except (ValueError, OverflowError) as exc:
        raise DataValidationError(f"{name} exceeds the supported numeric range.") from exc
    if not 0 <= result < math.inf:
        raise DataValidationError(f"{name} must be a nonnegative finite regularization scale.")
    return result


def _panel(outcomes: ArrayLike, start: int) -> tuple[NDArray[np.float64], int]:
    y = numeric_array(outcomes, dimensions=(2,), minimum_rows=3)
    if y.shape[0] > 500 or y.shape[1] > 5_000:
        raise DataValidationError("Synthetic panel supports up to 500 units and 5000 periods.")
    cutoff = _index(start, 2, min(500, y.shape[1] - 1), "First treated period")
    if isinstance(outcomes, pd.DataFrame):
        if (
            not outcomes.index.is_unique
            or not outcomes.columns.is_unique
            or not outcomes.columns.is_monotonic_increasing
        ):
            raise DataValidationError(
                "Synthetic panel needs unique unit rows and distinct chronological period columns."
            )
    if np.max(np.abs(y)) > np.finfo(float).max / 8:
        raise DataValidationError("Synthetic panel outcomes exceed supported numeric range; rescale first.")
    return y, cutoff


def _simplex(x: NDArray[np.float64], y: NDArray[np.float64], zeta: float, *, intercept: bool) -> NDArray[np.float64]:
    # Minimize mean squared mismatch + zeta**2 * ||w||². The
    # optional intercept has a closed-form profile (column centering).
    count, dim = x.shape
    scale = max(float(np.max(np.abs(x))), float(np.max(np.abs(y))), zeta, np.finfo(float).tiny)
    matrix = x / scale
    target = y / scale
    if intercept:
        matrix -= matrix.mean(axis=0)
        target -= target.mean()
    else:
        shared_origin = target[0]
        matrix -= shared_origin
        target -= shared_origin
    # Centering can make the normalized residual tiny. Rescale once more
    # so the optimizer sees the actual variation, not an arbitrary offset.
    spread = max(float(np.max(np.abs(matrix))), float(np.max(np.abs(target))), zeta / scale, np.finfo(float).tiny)
    matrix /= spread
    target /= spread
    ridge = ((zeta / scale) / spread) ** 2
    inv_count = 1 / count

    def loss(w: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        r = matrix @ w - target
        return (float((r @ r) * inv_count + ridge * (w @ w)), 2 * (matrix.T @ r * inv_count + ridge * w))

    uniform = np.full(dim, 1.0 / dim)
    fit = minimize(
        loss,
        uniform,
        method="SLSQP",
        jac=True,
        bounds=[(0.0, 1.0)] * dim,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(dim)}],
        options={"maxiter": 2_000, "ftol": 1e-14},
    )
    candidate = np.asarray(fit.x, dtype=float)
    if (
        not fit.success
        or not np.isfinite(candidate).all()
        or np.min(candidate) < -1e-10
        or abs(float(candidate.sum()) - 1.0) > 1e-8
    ):
        raise CausalInferenceError("Synthetic weight optimization did not converge to a feasible simplex.")
    weights = np.maximum(candidate, 0.0)
    weights /= weights.sum()
    # Polish the active face as an equality-constrained least-squares fit.
    # SLSQP stops on squared loss, so its final weight error can be much
    # larger than its loss tolerance, especially in nearly exact matches.
    active = np.flatnonzero(weights > 1e-10)
    for _ in range(min(len(active), 10)):
        radius = len(active)
        if radius == 0:
            break
        middle = np.full(radius, 1 / radius)
        face_design = matrix[:, active] / math.sqrt(count)
        face_target = target / math.sqrt(count)
        if ridge > 0:
            face_design = np.vstack((face_design, math.sqrt(ridge) * np.eye(radius)))
            face_target = np.r_[face_target, np.zeros(radius)]
        try:
            basis, _ = np.linalg.qr(np.ones((radius, 1)), mode="complete")
            tangent = basis[:, 1:]
            residual_target = face_target - face_design @ middle
            face = middle + tangent @ np.linalg.lstsq(face_design @ tangent, residual_target, rcond=None)[0]
        except np.linalg.LinAlgError:
            # The feasible QP result is still usable if it passes the gap check.
            break
        if np.min(face) < -1e-12:
            active = np.delete(active, int(np.argmin(face)))
            continue
        polished = np.zeros(dim)
        polished[active] = np.maximum(face, 0)
        polished /= polished.sum()
        objective, polished_gradient = loss(polished)
        if objective <= loss(weights)[0] + 1e-15 and polished_gradient @ polished - polished_gradient.min() <= 1e-7:
            weights = polished
        break
    _, gradient = loss(weights)
    # On a simplex the best linearized feasible move puts all mass at
    # the minimum gradient coordinate. A nonzero gap bounds suboptimality.
    if float(gradient @ weights - gradient.min()) > 1e-6:
        raise CausalInferenceError("Synthetic weight optimization did not meet its optimality tolerance.")
    return weights


def _units(treated_units: tuple[int, ...], size: int, method: SyntheticPanelMethod) -> tuple[int, ...]:
    if not isinstance(treated_units, tuple) or not 1 <= len(treated_units) <= size - 2:
        raise DataValidationError(
            "Provide treated row positions as a nonempty tuple with at least two untreated donors."
        )
    ids = tuple(_index(i, 0, size - 1, "Treated unit position") for i in treated_units)
    if len(set(ids)) != len(ids) or (method == "sc" and len(ids) != 1):
        raise DataValidationError(
            "Treated unit positions must be distinct; classic synthetic control supports one treated unit."
        )
    return ids


def _safe_mean(x: NDArray[np.float64], *, axis: int) -> NDArray[np.float64]:
    return np.asarray(np.sum(x / x.shape[axis], axis=axis), dtype=float)


def _estimate(
    panel: NDArray[np.float64],
    start: int,
    treated: tuple[int, ...],
    method: SyntheticPanelMethod,
    unit_zn: float | None = None,
    time_zn: float | None = None,
) -> SyntheticPanelResult:
    donors = tuple(i for i in range(len(panel)) if i not in treated)
    donor = panel[list(donors)]
    target_pre = _safe_mean(panel[list(treated), :start], axis=0)
    control_pre = donor[:, :start]
    post_periods = panel.shape[1] - start
    # Penalty scales are outcome units, so SDID's unit defaults adapt to
    # the pre-period standard deviation of donor first differences.
    pre_zeta = 0.0
    if method == "sdid" and (unit_zn is None or time_zn is None):
        magnitude = max(float(np.max(np.abs(control_pre))), np.finfo(float).tiny)
        pre_zeta = float(np.diff(control_pre / magnitude, axis=1).std(ddof=1)) * magnitude
    unit = (
        (float((len(treated) * post_periods) ** 0.25) * pre_zeta if unit_zn is None else unit_zn)
        if method == "sdid"
        else 0.0
    )
    if not math.isfinite(unit):
        raise DataValidationError("Synthetic DiD regularization scale overflowed; rescale outcomes.")
    w = _simplex(control_pre.T, target_pre, unit, intercept=(method == "sdid"))
    observed = _safe_mean(panel[list(treated)], axis=0)
    prediction = w @ donor
    time = None
    pre_weights = None
    adjustment = 0.0
    if method == "sdid":
        time = 1e-6 * pre_zeta if time_zn is None else time_zn
        donor_post = _safe_mean(donor[:, start:], axis=1)
        lam = _simplex(control_pre, donor_post, time, intercept=True)
        pre_weights = tuple(map(float, lam))
        adjustment = float(lam @ (observed[:start] - prediction[:start]))
        prediction += adjustment
    gap = observed - prediction

    def rms(v: NDArray[np.float64]) -> float:
        scale = float(np.max(np.abs(v)))
        return float(np.sqrt(np.mean((v / scale) ** 2))) * scale if scale else 0.0

    return SyntheticPanelResult(
        method,
        start,
        treated,
        donors,
        tuple(map(float, w)),
        pre_weights,
        tuple(map(float, observed)),
        tuple(map(float, prediction)),
        tuple(map(float, gap)),
        float(_safe_mean(gap[start:], axis=0)),
        rms(gap[:start]),
        rms(gap[start:]),
        adjustment,
        unit,
        time,
    )


def synthetic_control(outcomes: ArrayLike, *, treated_unit: int, treatment_start: int) -> SyntheticPanelResult:
    """Fit outcome-only simplex synthetic control with equal pre-period weights.

    Rows are units and columns are contiguous ordered periods. One unit
    adopts at `treatment_start` (zero-based), donors always remain untreated.
    No post-treatment outcome enters the fitting loss. Good pre-fit alone
    does not identify a causal effect. Check donor comparability, no spillovers,
    no anticipation, and the stability of the pretreatment relationship.
    """
    panel, cutoff = _panel(outcomes, treatment_start)
    return _estimate(panel, cutoff, _units((treated_unit,), len(panel), "sc"), "sc")


def synthetic_did(
    outcomes: ArrayLike,
    *,
    treated_units: tuple[int, ...],
    treatment_start: int,
    unit_penalty: float | None = None,
    time_penalty: float | None = None,
) -> SyntheticPanelResult:
    """Estimate balanced common-adoption SDID with intercept-adjusted weights.

    Fit unit weights using pre outcomes and time weights using only untreated
    donors. The fitted weighted pre-period gap is subtracted from the post
    gap. Penalty scales are in outcome units (squared in the objectives).
    Does not accommodate staggered treatment, donor exposure, spillovers,
    missing periods, or covariate adjustment.
    """
    panel, cutoff = _panel(outcomes, treatment_start)
    units = _units(treated_units, len(panel), "sdid")
    unit = None if unit_penalty is None else _real(unit_penalty, "Unit penalty")
    time = None if time_penalty is None else _real(time_penalty, "Time penalty")
    return _estimate(panel, cutoff, units, "sdid", unit, time)


def synthetic_panel_placebos(
    outcomes: ArrayLike,
    *,
    method: SyntheticPanelMethod,
    treated_units: tuple[int, ...],
    treatment_start: int,
    placebo_start: int | None = None,
) -> SyntheticPanelPlacebos:
    """Refit on never-treated donor cohorts and optionally a pretreatment cutoff.

    The actual treated cohort is excluded altogether from in-space placebo
    fits. No in-time fit can use post-treatment outcomes. These refits are
    descriptive; their rank is not automatically a randomization p-value.
    Only small, fully enumerated donor cohorts are supported.
    """
    if method not in ("sc", "sdid"):
        raise DataValidationError("Placebo method must be 'sc' or 'sdid'.")
    panel, cutoff = _panel(outcomes, treatment_start)
    units = _units(treated_units, len(panel), method)
    donors = tuple(i for i in range(len(panel)) if i not in units)
    cohort_size = len(units)
    if len(donors) < cohort_size + 2 or math.comb(len(donors), cohort_size) > 100:
        raise DataValidationError("Placebos require two remaining donors and at most 100 comparison cohorts.")
    observed = _estimate(panel, cutoff, units, method)
    never_treated = panel[list(donors)]
    simulated = []
    for row_ids in combinations(range(len(donors)), cohort_size):
        estimate = _estimate(never_treated, cutoff, row_ids, method)
        # Restore original row positions (paths retain original period positions).
        simulated.append(
            replace(
                estimate,
                treated_units=tuple(donors[i] for i in row_ids),
                donor_units=tuple(donors[i] for i in estimate.donor_units),
            )
        )
    in_time = None
    if placebo_start is not None:
        backdated = _index(placebo_start, 2, cutoff - 1, "In-time placebo first period")
        in_time = _estimate(panel[:, :cutoff], backdated, units, method)
    return SyntheticPanelPlacebos(observed, tuple(simulated), in_time)
