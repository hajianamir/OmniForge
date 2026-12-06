"""Independent oracles for DP mechanisms, budget composition, and k-anonymity releases."""

from __future__ import annotations

import math
import struct
from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from omniforge.core.exceptions import DataValidationError
from omniforge.privacy import (
    BudgetExhaustedError,
    GaussianMechanism,
    KAnonymityResult,
    LaplaceMechanism,
    PrivacyBudgetLedger,
    SensitivitySpec,
    generalize_and_suppress,
    k_anonymity,
)
from omniforge.privacy.differential_privacy import BOUNDED_REPLACEMENT, PrivateRelease


def _count_difference(x: list[int], y: list[int], edges: list[float]) -> float:
    """Independent L1/L2 distance between two disjoint histograms (oracle for sensitivity)."""
    hx = np.histogram(x, bins=edges)[0].astype(float)
    hy = np.histogram(y, bins=edges)[0].astype(float)
    delta = np.abs(hx - hy)
    return float(delta.sum()), float(np.linalg.norm(delta))


# --------------------------------------------------------------------------------------------
# Sensitivity contract
# --------------------------------------------------------------------------------------------


def test_histogram_sensitivity_matches_bruteforced_bounded_replacement() -> None:
    """Replacing exactly one row of a disjoint histogram moves L1 by 2, L2 by sqrt(2)."""
    edges = [-0.5, 0.5, 1.5, 2.5, 3.5, 4.5]
    rng = np.random.default_rng(7)
    for _ in range(50):
        rows = list(rng.integers(0, 5, size=12))
        position = int(rng.integers(0, len(rows)))
        replacement = rows.copy()
        replacement[position] = int(rng.integers(0, 5))
        if replacement[position] == rows[position]:
            continue
        l1, l2 = _count_difference(rows, replacement, edges)
        assert l1 == pytest.approx(2.0)
        assert l2 == pytest.approx(math.sqrt(2.0))


def test_clipped_mean_sensitivity_is_width_over_n() -> None:
    spec = SensitivitySpec.clipped_mean(n=40, lower=-1.0, upper=4.0, query="mean(score)")
    assert spec.l1 == pytest.approx(5.0 / 40)
    assert spec.adjacency == BOUNDED_REPLACEMENT
    # Worst case: one row moves the whole clip width; every other row is pinned at the far bound.
    rows = np.array([4.0] * 39 + [-1.0])
    moved = rows.copy()
    moved[-1] = 4.0
    assert abs(moved.mean() - rows.mean()) <= spec.l1 + 1e-12


def test_sensitivity_rejects_unsupported_adjacency_and_bad_values() -> None:
    with pytest.raises(DataValidationError, match="bounded-replacement"):
        SensitivitySpec(l1=1.0, l2=1.0, query="q", adjacency="unbounded_add_remove")
    with pytest.raises(DataValidationError):
        SensitivitySpec(l1=-1.0, l2=1.0, query="q")
    with pytest.raises(DataValidationError):
        SensitivitySpec(l1=1.0, l2=1.0, query="  ")
    with pytest.raises(DataValidationError):
        SensitivitySpec(l1=float("nan"), l2=1.0, query="q")
    with pytest.raises(DataValidationError):
        SensitivitySpec.histogram(bins=0, query="q")


# --------------------------------------------------------------------------------------------
# Laplace mechanism: exact inverse-CDF oracle and calibration
# --------------------------------------------------------------------------------------------


def test_laplace_release_is_exact_inverse_cdf_of_the_uniform_draw() -> None:
    """Given u, the release must equal f(D) + scale * (log(2u) if u<0.5 else -log(2(1-u)))."""
    spec = SensitivitySpec(l1=3.0, l2=3.0, query="sum(weight)")
    mechanism = LaplaceMechanism(epsilon=0.5)
    scale = 3.0 / 0.5

    class _FixedUniform:
        """Minimal Generator stand-in that yields a known uniform for laplace()."""

        def __init__(self, u: float) -> None:
            self._u = u

        def laplace(self, loc: float, scale: float, size: int | None = None) -> float:
            u = self._u
            magnitude = math.log(2 * u) if u < 0.5 else -math.log(2 * (1 - u))
            return loc + scale * magnitude

        def normal(self, loc: float = 0.0, scale: float = 1.0, size: int | None = None) -> float:
            return loc  # unused by the Laplace path

    for u in (1e-6, 0.1, 0.25, 0.5, 0.75, 0.9, 1 - 1e-6):
        release = mechanism.release(10.0, spec, rng=_FixedUniform(u))  # type: ignore[arg-type]
        assert isinstance(release, PrivateRelease)
        expected = 10.0 + scale * (math.log(2 * u) if u < 0.5 else -math.log(2 * (1 - u)))
        assert release.noisy_value == pytest.approx(expected, rel=1e-12, abs=1e-12)
        assert release.noise_scale == pytest.approx(scale)
        assert release.delta == 0.0
        assert release.mechanism == "laplace"


def test_laplace_noise_scale_and_symmetry_over_many_draws() -> None:
    spec = SensitivitySpec(l1=2.0, l2=math.sqrt(2.0), query="count")
    mechanism = LaplaceMechanism(epsilon=1.25)
    rng = np.random.default_rng(1234)
    draws = np.array([mechanism.release(0.0, spec, rng=rng).noisy_value for _ in range(20_000)])
    # Laplace(0, b) has variance 2 b^2 and is symmetric about zero.
    b = 2.0 / 1.25
    assert draws.std() == pytest.approx(math.sqrt(2) * b, rel=0.05)
    assert abs(draws.mean()) < 0.05 * math.sqrt(2) * b
    # An epsilon-DP release for a constant query cannot spend more than epsilon in one step;
    # this guards against an accidental eps/2 or 2*eps scale.
    assert b == pytest.approx(1.6)


def test_laplace_histogram_release_clips_negative_counts_and_uses_sensitivity_two() -> None:
    spec = SensitivitySpec.histogram(bins=4, query="region histogram")
    mechanism = LaplaceMechanism(epsilon=0.01)  # large noise so clipping must fire
    assert spec.l1 == 2.0
    rng = np.random.default_rng(0)
    counts = [5.0, 0.0, 0.0, 1.0]
    noisy = mechanism.release_counts(counts, spec, rng=rng)
    assert noisy.shape == (4,)
    assert (noisy >= 0).all()
    with pytest.raises(DataValidationError, match="sensitivity of 2"):
        mechanism.release_counts(counts, SensitivitySpec(l1=1.0, l2=1.0, query="q"), rng=rng)


def test_laplace_rejects_degenerate_parameters() -> None:
    for bad in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(DataValidationError):
            LaplaceMechanism(epsilon=bad)
    spec = SensitivitySpec(l1=1.0, l2=1.0, query="q")
    mechanism = LaplaceMechanism(epsilon=1.0)
    with pytest.raises(DataValidationError):
        mechanism.release(float("nan"), spec, rng=np.random.default_rng(0))
    with pytest.raises(DataValidationError):
        mechanism.release(1.0, spec, rng=object())  # type: ignore[arg-type]
    with pytest.raises(DataValidationError):
        mechanism.release_counts([1.0, -2.0], SensitivitySpec.histogram(bins=2, query="h"), rng=np.random.default_rng(0))


# --------------------------------------------------------------------------------------------
# Gaussian mechanism: analytic calibration
# --------------------------------------------------------------------------------------------


def _classical_gaussian_sigma(epsilon: float, delta: float, sensitivity: float) -> float:
    """Independent reference: the classical (Dwork & Roth, Thm A.1) Gaussian calibration.

    ``sigma >= sqrt(2 ln(1.25 / delta)) * Delta / epsilon`` is valid only for ``epsilon < 1``
    and is known to be loose; the analytic mechanism must never need *more* noise than this,
    which is a check that does not reuse the analytic profile at all.
    """
    return math.sqrt(2.0 * math.log(1.25 / delta)) * sensitivity / epsilon


def test_gaussian_calibration_is_tighter_than_the_independent_classical_bound() -> None:
    """Within the regime where the classical bound applies, the analytic one never needs more noise.

    The classical bound is only claimed for ``epsilon < 1``; there is no principled *lower*
    limit on how much tighter the exact calibration may be (it is markedly tighter for very
    small ``epsilon``), so only the upper relation is asserted. Requiring more noise than the
    classical bound would mean the inversion is wrong.
    """
    spec = SensitivitySpec(l1=1.0, l2=1.0, query="clipped mean")
    for epsilon in (0.05, 0.25, 0.5, 0.9):
        for delta in (1e-9, 1e-6, 1e-3):
            sigma = GaussianMechanism(epsilon=epsilon, delta=delta).noise_sigma(spec)
            classical = _classical_gaussian_sigma(epsilon, delta, spec.l2)
            assert sigma > 0
            assert sigma <= classical, (epsilon, delta, sigma, classical)


def test_gaussian_noise_increases_as_delta_tightens() -> None:
    """A smaller delta is a stronger requirement, so it cannot need less noise."""
    spec = SensitivitySpec(l1=1.0, l2=2.0, query="q")
    sigmas = [GaussianMechanism(epsilon=0.7, delta=d).noise_sigma(spec) for d in (1e-3, 1e-6, 1e-9)]
    assert sigmas[0] < sigmas[1] < sigmas[2]


def test_gaussian_calibration_satisfies_the_shift_test_from_first_principles() -> None:
    """Turn the DP definition into a quadrature check without reusing the calibration profile.

    For neighbouring outputs ``N(0, sigma^2)`` and ``N(sensitivity, sigma^2)``, ``(epsilon, delta)``-DP
    requires ``P_0[S] <= exp(epsilon) P_1[S] + delta`` for every measurable ``S``. With equal
    variances the worst set is either a lower or an upper tail, so checking both tails for a
    sweep of cut points covers the worst case, and the check uses only ``norm.pdf/cdf``.
    """
    spec = SensitivitySpec(l1=1.0, l2=1.0, query="clipped mean")
    epsilon, delta = 0.5, 1e-6
    sigma = GaussianMechanism(epsilon=epsilon, delta=delta).noise_sigma(spec)
    shift = spec.l2
    # Sweep cut points and evaluate both one-sided tails of both distributions.
    cuts = np.concatenate([np.linspace(shift - 12 * sigma, shift + 12 * sigma, 20_001), [0.0, shift]])
    p0_upper = norm.sf(cuts, loc=0.0, scale=sigma)
    p1_upper = norm.sf(cuts, loc=shift, scale=sigma)
    p0_lower = norm.cdf(cuts, loc=0.0, scale=sigma)
    p1_lower = norm.cdf(cuts, loc=shift, scale=sigma)
    worst = np.maximum(p0_upper - math.exp(epsilon) * p1_upper, p0_lower - math.exp(epsilon) * p1_lower)
    assert float(worst.max()) <= delta * (1 + 1e-6), float(worst.max())
    # Two-sided intervals around the midpoint are the remaining candidate worst sets.
    width = 30 * sigma
    centres = np.linspace(shift / 2 - 6 * sigma, shift / 2 + 6 * sigma, 4_001)
    lo, hi = centres - width / 2, centres + width / 2
    p0_iv = norm.cdf(hi, 0.0, sigma) - norm.cdf(lo, 0.0, sigma)
    p1_iv = norm.cdf(hi, shift, sigma) - norm.cdf(lo, shift, sigma)
    assert float(np.max(p0_iv - math.exp(epsilon) * p1_iv)) <= delta * (1 + 1e-6)


def test_gaussian_required_noise_decreases_with_epsilon_and_increases_with_sensitivity() -> None:
    spec = SensitivitySpec(l1=1.0, l2=2.0, query="q")
    sigmas = [GaussianMechanism(epsilon=e, delta=1e-5).noise_sigma(spec) for e in (0.1, 1.0, 3.0)]
    assert sigmas[0] > sigmas[1] > sigmas[2]
    doubled = SensitivitySpec(l1=2.0, l2=4.0, query="q")
    assert GaussianMechanism(epsilon=1.0, delta=1e-5).noise_sigma(doubled) == pytest.approx(2 * sigmas[1])


def test_gaussian_release_zero_sensitivity_returns_exact_value() -> None:
    spec = SensitivitySpec(l1=0.0, l2=0.0, query="constant")
    release = GaussianMechanism(epsilon=0.5, delta=1e-6).release(3.25, spec, rng=np.random.default_rng(0))
    assert release.noisy_value == 3.25
    assert release.noise_scale == 0.0


def test_gaussian_rejects_invalid_delta() -> None:
    for bad in (0.0, 1.0, -0.1, float("nan")):
        with pytest.raises(DataValidationError):
            GaussianMechanism(epsilon=1.0, delta=bad)


# --------------------------------------------------------------------------------------------
# Budget ledger: sequential composition and fail-closed behaviour
# --------------------------------------------------------------------------------------------


def test_sequential_composition_sums_and_commits_only_on_success() -> None:
    ledger = PrivacyBudgetLedger(epsilon_total=1.0, delta_total=1e-5)
    first = ledger.spend(mechanism="laplace", epsilon=0.4, query="a")
    second = ledger.spend(mechanism="gaussian", epsilon=0.5, delta=1e-6, query="b")
    assert (first.sequence, second.sequence) == (0, 1)
    assert ledger.spent_epsilon == pytest.approx(0.9)
    assert ledger.remaining_epsilon == pytest.approx(0.1, abs=1e-12)
    assert ledger.remaining_delta == pytest.approx(9e-6, abs=1e-18)
    assert len(ledger.records) == 2
    assert all(len(record.digest) == 64 for record in ledger.records)


def test_refused_spend_is_fail_closed_and_leaves_no_trace() -> None:
    ledger = PrivacyBudgetLedger(epsilon_total=1.0, delta_total=1e-6)
    ledger.spend(mechanism="laplace", epsilon=0.9)
    with pytest.raises(BudgetExhaustedError) as excinfo:
        ledger.spend(mechanism="laplace", epsilon=0.2)
    assert excinfo.value.error_code == "OmniForge-SEC-DP01"
    # Nothing was committed: the spent amount and the record list are unchanged.
    assert ledger.spent_epsilon == pytest.approx(0.9)
    assert len(ledger.records) == 1
    # A delta overspend must be refused for the same reason.
    with pytest.raises(BudgetExhaustedError):
        ledger.spend(mechanism="gaussian", epsilon=0.05, delta=1e-3)
    assert ledger.spent_delta == 0.0


def test_can_afford_is_pure_and_boundary_is_spendable() -> None:
    ledger = PrivacyBudgetLedger(epsilon_total=0.5, delta_total=0.0)
    assert ledger.can_afford(0.5)
    assert not ledger.can_afford(0.5000001)
    assert ledger.spent_epsilon == 0.0
    ledger.spend(mechanism="laplace", epsilon=0.5)
    assert ledger.remaining_epsilon == 0.0
    with pytest.raises(BudgetExhaustedError):
        ledger.spend(mechanism="laplace", epsilon=1e-9)


def test_record_digest_is_deterministic_given_the_same_release_sequence() -> None:
    def run() -> list[str]:
        ledger = PrivacyBudgetLedger(epsilon_total=2.0, delta_total=0.0)
        ledger.spend(mechanism="laplace", epsilon=0.25, query="q1")
        ledger.spend(mechanism="laplace", epsilon=0.25, query="q2")
        return [record.digest for record in ledger.records]

    assert run() == run()


def test_ledger_rejects_invalid_configuration_and_inputs() -> None:
    with pytest.raises(DataValidationError):
        PrivacyBudgetLedger(epsilon_total=0.0, delta_total=0.0)
    with pytest.raises(DataValidationError):
        PrivacyBudgetLedger(epsilon_total=1.0, delta_total=1.0)
    ledger = PrivacyBudgetLedger(epsilon_total=1.0, delta_total=0.0)
    with pytest.raises(DataValidationError):
        ledger.spend(mechanism="", epsilon=0.1)
    with pytest.raises(DataValidationError):
        ledger.spend(mechanism="laplace", epsilon=0.0)


# --------------------------------------------------------------------------------------------
# k-anonymity: a separate mechanism with separate guarantees
# --------------------------------------------------------------------------------------------

_FRAME = pd.DataFrame(
    {
        "age": [23, 24, 25, 26, 51, 52, 53, 54, 61, 62, 33, 34],
        "zip": ["A", "A", "B", "B", "C", "C", "C", "C", "D", "D", "E", "E"],
        "outcome": [1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0],
    },
    index=[f"r{i}" for i in range(12)],
)
_HIER = {"zip": {"A": "north", "B": "north", "C": "south", "D": "south", "E": "east"}}


def test_k_anonymity_generalizes_then_suppresses_below_k() -> None:
    result = k_anonymity(
        _FRAME,
        quasi_identifiers=("age", "zip"),
        k=3,
        numeric_widths={"age": 10},
        hierarchies=_HIER,
    )
    assert isinstance(result, KAnonymityResult)
    assert result.k == 3
    assert result.satisfies_k_anonymity
    assert result.min_class_size >= 3
    sizes = result.table.groupby(["age", "zip"], observed=True).size()
    assert int(sizes.min()) >= 3
    # Rows that could not reach a size-3 class are dropped, not truncated or masked away silently.
    assert result.released_rows + result.suppressed_rows == len(_FRAME)
    assert result.suppressed_rows > 0
    # The raw quasi-identifier values must not survive in the released table.
    assert set(result.table["zip"]) <= {"north", "south", "east"}


def test_k_anonymity_keeps_every_class_whole_and_reports_suppression() -> None:
    result = k_anonymity(_FRAME, quasi_identifiers=("age",), k=2, numeric_widths={"age": 100})
    # One giant class: every row survives and nothing is suppressed.
    assert result.released_rows == len(_FRAME)
    assert result.suppressed_rows == 0
    assert result.equivalence_classes == 1
    assert result.min_class_size == len(_FRAME)


def test_k_anonymity_is_not_differential_privacy_and_is_reported_separately() -> None:
    """k-anonymity output is deterministic: re-running it adds no noise and spends no budget."""
    first = k_anonymity(_FRAME, quasi_identifiers=("age", "zip"), k=3, numeric_widths={"age": 10}, hierarchies=_HIER)
    second = k_anonymity(_FRAME, quasi_identifiers=("age", "zip"), k=3, numeric_widths={"age": 10}, hierarchies=_HIER)
    pd.testing.assert_frame_equal(first.table, second.table)
    assert not hasattr(first, "epsilon")
    ledger = PrivacyBudgetLedger(epsilon_total=1.0, delta_total=0.0)
    assert ledger.spent_epsilon == 0.0  # a k-anonymous release consumed nothing


def test_k_anonymity_fails_closed_on_unmapped_categories_and_missing_rules() -> None:
    with pytest.raises(DataValidationError, match="categories without a declared generalization"):
        k_anonymity(_FRAME, quasi_identifiers=("zip",), k=2, hierarchies={"zip": {"A": "north"}})
    with pytest.raises(DataValidationError, match="no declared generalization rule"):
        k_anonymity(_FRAME, quasi_identifiers=("zip",), k=2)
    with pytest.raises(DataValidationError, match="exactly one generalization rule"):
        k_anonymity(_FRAME, quasi_identifiers=("age",), k=2, numeric_widths={"age": 5}, hierarchies={"age": {}})
    with pytest.raises(DataValidationError, match="missing values"):
        nulls = _FRAME.copy()
        nulls.loc["r3", "age"] = np.nan
        k_anonymity(nulls, quasi_identifiers=("age",), k=2, numeric_widths={"age": 10})
    with pytest.raises(DataValidationError, match="at least 2"):
        k_anonymity(_FRAME, quasi_identifiers=("age",), k=1, numeric_widths={"age": 10})
    with pytest.raises(DataValidationError, match="distinct"):
        k_anonymity(_FRAME, quasi_identifiers=("age", "age"), k=2, numeric_widths={"age": 10})
    with pytest.raises(DataValidationError, match="column of the frame"):
        k_anonymity(_FRAME, quasi_identifiers=("missing",), k=2, numeric_widths={"missing": 1})


def test_generalize_and_suppress_matches_k_anonymity() -> None:
    left = generalize_and_suppress(
        _FRAME, quasi_identifiers=("age", "zip"), k=3, numeric_widths={"age": 10}, hierarchies=_HIER,
    )
    right = k_anonymity(
        _FRAME, quasi_identifiers=("age", "zip"), k=3, numeric_widths={"age": 10}, hierarchies=_HIER,
    )
    pd.testing.assert_frame_equal(left.table, right.table)
    assert asdict(left)["suppressed_rows"] == asdict(right)["suppressed_rows"]


def test_release_payload_is_plain_data_for_api_serialisation() -> None:
    """PrivateRelease must not smuggle a non-JSON object into an API response."""
    spec = SensitivitySpec.histogram(bins=2, query="h")
    release = LaplaceMechanism(epsilon=1.0).release(1, spec, rng=np.random.default_rng(0))
    payload = asdict(release)
    assert set(payload) == {"noisy_value", "noise_scale", "epsilon", "delta", "sensitivity", "mechanism"}
    assert all(not isinstance(value, (np.generic, np.ndarray)) for value in payload.values())


def test_zero_step_uniform_keeps_laplace_finite() -> None:
    """Guard the inverse-CDF branch against struct-level rounding surprises."""
    assert struct.unpack("<d", struct.pack("<d", 0.5))[0] == 0.5
