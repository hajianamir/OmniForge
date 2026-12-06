"""Enumerated simplex faces, weighted fixed effects, and placebo controls."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray

from omniforge.causal import synthetic_control, synthetic_did, synthetic_panel_placebos
from omniforge.core.exceptions import DataValidationError


def _face_oracle(x: NDArray[np.float64], y: NDArray[np.float64], zeta: float, intercept: bool) -> NDArray[np.float64]:
    """Solve the equality-constrained KKT systems for all simplex faces."""
    rows, n = x.shape
    best = math.inf
    selected = np.zeros(n)
    for size in range(1, n + 1):
        for ids in itertools.combinations(range(n), size):
            design = x[:, ids]
            if intercept:
                design = np.c_[design, np.ones(rows)]
            width = design.shape[1]
            ridge = np.r_[np.full(size, rows * zeta**2), np.zeros(width - size)]
            eq = np.r_[np.ones(size), np.zeros(width - size)]
            kkt = np.block([[design.T @ design + np.diag(ridge), eq[:, None]], [eq[None, :], np.zeros((1, 1))]])
            fitted = np.linalg.lstsq(kkt, np.r_[design.T @ y, 1.0], rcond=None)[0][:-1]
            if fitted[:size].min() < -1e-9 or abs(fitted[:size].sum() - 1) > 1e-9:
                continue
            loss = np.mean((design @ fitted - y) ** 2) + zeta**2 * (fitted[:size] @ fitted[:size])
            if loss < best:
                best = loss
                selected[:] = 0
                selected[list(ids)] = fitted[:size]
    assert math.isfinite(best)
    return selected


@pytest.mark.parametrize("seed", [9, 88, 546, 1691])
def test_synthetic_control_matches_all_simplex_faces(seed: int) -> None:
    y = np.random.default_rng(seed).normal(size=(6, 12))
    fit = synthetic_control(y, treated_unit=2, treatment_start=8)
    donor = y[list(fit.donor_units)]
    expected = _face_oracle(donor[:, :8].T, y[2, :8], 0.0, False)
    np.testing.assert_allclose(fit.donor_weights, expected, atol=2e-7)
    np.testing.assert_allclose(fit.counterfactual_path, expected @ donor, atol=2e-7)
    assert fit.att == pytest.approx(np.mean(y[2, 8:] - expected @ donor[:, 8:]), abs=2e-7)
    assert fit.pre_weights is None
    assert fit.level_adjustment == 0


@pytest.mark.parametrize("seed", [2, 17, 88, 96])
def test_sdid_matches_two_weight_oracles_and_explicit_twfe(seed: int) -> None:
    rng = np.random.default_rng(seed)
    y = rng.normal(size=(7, 12)) + np.arange(7)[:, None] + rng.normal(size=(7, 1)) @ rng.normal(size=(1, 12))
    start = 7
    treated = (1, 4)
    got = synthetic_did(y, treated_units=treated, treatment_start=start, unit_penalty=0.6, time_penalty=0.23)
    donors = y[list(got.donor_units)]
    active = y[list(treated)]
    np.testing.assert_allclose(
        got.donor_weights, _face_oracle(donors[:, :start].T, active[:, :start].mean(axis=0), 0.6, True), atol=3e-7
    )
    assert got.pre_weights is not None
    np.testing.assert_allclose(
        got.pre_weights, _face_oracle(donors[:, :start], donors[:, start:].mean(axis=1), 0.23, True), atol=3e-7
    )
    unit_weights = np.empty(len(y))
    unit_weights[list(got.donor_units)] = got.donor_weights
    unit_weights[list(treated)] = 1 / len(treated)
    times = y.shape[1]
    time_weights = np.r_[got.pre_weights, np.full(times - start, 1 / (times - start))]
    # Fixed effects need not be full rank if some simplex weights are zero.
    # Include one intercept per unit, then time dummies and the treatment.
    treatment = np.isin(np.arange(len(y)), treated)[:, None] & (np.arange(times)[None, :] >= start)
    design = np.c_[
        np.repeat(np.eye(len(y)), times, axis=0), np.tile(np.eye(times)[:, 1:], (len(y), 1)), treatment.ravel()
    ]
    weights = np.sqrt(np.outer(unit_weights, time_weights)).ravel()
    model = np.linalg.lstsq(design * weights[:, None], y.ravel() * weights, rcond=None)[0]
    assert got.att == pytest.approx(model[-1], abs=1e-10)
    assert np.dot(got.pre_weights, np.asarray(got.gap_path)[:start]) == pytest.approx(0, abs=1e-12)
    contaminated = y.copy()
    contaminated[list(treated), start:] += 20
    altered = synthetic_did(
        contaminated, treated_units=treated, treatment_start=start, unit_penalty=0.6, time_penalty=0.23
    )
    assert altered.donor_weights == got.donor_weights
    assert altered.pre_weights == got.pre_weights
    assert altered.att == pytest.approx(got.att + 20)


def test_synthetic_designs_recover_effects_and_check_placebos_without_leakage() -> None:
    rng = np.random.default_rng(747)
    t0 = 14
    donors = rng.normal(size=(5, 20)) + np.linspace(0, 4, 20)
    w = np.array([0.3, 0.0, 0.7, 0.0, 0.0])
    treated = w @ donors
    treated[t0:] += 5
    y = np.vstack((treated, donors))
    fit = synthetic_control(y, treated_unit=0, treatment_start=t0)
    assert fit.att == pytest.approx(5, abs=2e-7)
    assert fit.pre_rmspe < 1e-7
    placebos = synthetic_panel_placebos(y, method="sc", treated_units=(0,), treatment_start=t0, placebo_start=7)
    assert placebos.observed == fit
    assert len(placebos.in_space) == 5
    assert all(0 not in item.donor_units and 0 not in item.treated_units for item in placebos.in_space)
    assert max(abs(p.att) for p in placebos.in_space) < 2
    assert placebos.in_time is not None
    assert len(placebos.in_time.gap_path) == t0
    assert abs(placebos.in_time.att) < 1e-7
    y[0] += 7  # Level shift is removed by SDID, not by classic SC.
    sdid = synthetic_did(y, treated_units=(0,), treatment_start=t0, unit_penalty=0.0, time_penalty=0.5)
    assert sdid.att == pytest.approx(5, abs=1e-7)
    assert sdid.level_adjustment == pytest.approx(7, abs=1e-7)


def test_default_penalty_and_sdid_placebo_cohorts() -> None:
    y = np.random.default_rng(42).normal(size=(7, 9))
    report = synthetic_panel_placebos(y, method="sdid", treated_units=(1, 3), treatment_start=6, placebo_start=3)
    noise = np.diff(y[list(report.observed.donor_units), :6], axis=1).std(ddof=1)
    assert report.observed.unit_penalty == pytest.approx(6**0.25 * noise)
    assert report.observed.time_penalty == pytest.approx(1e-6 * noise)
    assert len(report.in_space) == 10
    assert all(set(p.donor_units) | set(p.treated_units) == set(report.observed.donor_units) for p in report.in_space)
    assert report.in_time is not None and len(report.in_time.gap_path) == 6


def test_invalid_designs_and_in_time_placebo_cutoffs_fail_closed() -> None:
    y = np.random.default_rng(9).normal(size=(5, 8))
    for treatment_start in (0, 1, 8, True):
        with pytest.raises(DataValidationError, match="First treated"):
            synthetic_control(y, treated_unit=0, treatment_start=treatment_start)
    for roles in ((), (0, 0), (-1,), (1, 2, 3, 4), (True,)):
        with pytest.raises(DataValidationError):
            synthetic_did(y, treated_units=roles, treatment_start=4)
    frame = pd.DataFrame(y).iloc[:, ::-1]
    with pytest.raises(DataValidationError, match="chronological"):
        synthetic_control(frame, treated_unit=1, treatment_start=4)
    with pytest.raises(DataValidationError, match="penalty"):
        synthetic_did(y, treated_units=(1,), treatment_start=4, time_penalty=-0.01)
    with pytest.raises(DataValidationError, match="In-time"):
        synthetic_panel_placebos(y, method="sc", treated_units=(0,), treatment_start=4, placebo_start=4)
    with pytest.raises(DataValidationError, match="cohorts"):
        synthetic_panel_placebos(y[:3], method="sc", treated_units=(0,), treatment_start=4)
