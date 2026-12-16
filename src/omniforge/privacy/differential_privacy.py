"""(epsilon, delta)-differential privacy mechanisms with an explicit sensitivity contract.

Scope and guarantees
====================

Everything in this module is stated relative to a **privacy unit** and an **adjacency
relation**. The supported unit is one *row* (one individual) and the supported relation is
**bounded replacement**: two data sets are adjacent when they have the same number of rows
and differ in at most one row. Under that relation a disjoint histogram has L1 sensitivity
``2``, not ``1``; a clipped mean has sensitivity ``2 * bound / n``. The helpers below
compute these values so callers do not hand-write a wrong sensitivity.

What is provided:

* :class:`LaplaceMechanism` -- ``epsilon``-DP via Laplace noise with scale ``sensitivity / epsilon``.
* :class:`GaussianMechanism` -- ``(epsilon, delta)``-DP via the analytic Gaussian mechanism
  (Balle and Wang, 2018), which is calibrated for all ``epsilon`` rather than only the
  asymptotic ``epsilon < 1`` regime.
* :class:`PrivacyBudgetLedger` -- sequential composition with a fail-closed total budget.
  A ledger refuses a spend that would exceed its budget, and it refuses it *before* any
  noise is drawn, so a caller cannot obtain a release and discover afterwards that it was
  unaffordable.

What is **not** provided, and must not be inferred from this module:

* No parallel composition, no advanced composition, no Renyi/zCDP accountant. Only the
  basic sequential composition bound is implemented. A caller who needs advanced
  composition accounting needs an accountant that does not exist here yet.
* The ledger is an in-process object. It is not a durable, distributed budget store and
  gives no protection against two independently constructed ledgers. Durable accounting
  needs a transactional store outside this module.
* No side-channel resistance. Noise is drawn from ``numpy.random.Generator``; timing and
  memory access are not defended against, and this is not a constant-time implementation.
* Noise addition does not protect against a wrong sensitivity bound. The
  :class:`SensitivitySpec` helpers are small and local; every use is a claim a reviewer
  must check against the actual query.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from fractions import Fraction

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

from omniforge.core.exceptions import DataValidationError, SecurityError

#: The only adjacency relation implemented. Named so that callers cannot silently assume
#: unbounded add/remove adjacency, which has a different histogram sensitivity.
BOUNDED_REPLACEMENT = "bounded_replacement"


class PrivacyUnit(StrEnum):
    """The unit whose presence or value is protected."""

    ROW = "row"


def _finite(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise DataValidationError(f"{name} must be a finite real number.")
    return float(value)


def _positive(name: str, value: float) -> float:
    result = _finite(name, value)
    if result <= 0:
        raise DataValidationError(f"{name} must be strictly positive.")
    return result


@dataclass(frozen=True, slots=True)
class SensitivitySpec:
    """A global L1/L2 sensitivity value and the query it was derived for.

    ``l1`` and ``l2`` are kept separate because the Laplace mechanism consumes L1
    sensitivity while the Gaussian mechanism consumes L2. The ``query`` text is part of
    the release record: a sensitivity without a stated query is not reviewable.
    """

    l1: float
    l2: float
    query: str
    unit: PrivacyUnit = PrivacyUnit.ROW
    adjacency: str = BOUNDED_REPLACEMENT

    def __post_init__(self) -> None:
        for name in ("l1", "l2"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise DataValidationError(f"{name} sensitivity must be a finite non-negative number.")
        if not isinstance(self.query, str) or not self.query.strip():
            raise DataValidationError("A sensitivity specification must name the query it bounds.")
        if self.adjacency != BOUNDED_REPLACEMENT:
            raise DataValidationError(
                "Only bounded-replacement adjacency is implemented.",
                suggestions=["Recompute sensitivity for bounded replacement, or omit the DP release."],
            )

    @classmethod
    def histogram(cls, *, bins: int, query: str) -> SensitivitySpec:
        """L1/L2 sensitivity of a disjoint count histogram under bounded replacement.

        Replacing one row removes one count and adds one count, so the L1 change is ``2``
        (and the L2 change is ``sqrt(2)``) regardless of the number of bins. This matches
        the value already used by :mod:`omniforge.data.synthetic`; it is restated here so
        that DP callers cannot rely on the incorrect ``1`` from unbounded adjacency.
        """
        if isinstance(bins, bool) or not isinstance(bins, int) or bins < 1:
            raise DataValidationError("Histogram bin count must be a positive integer.")
        return cls(l1=2.0, l2=math.sqrt(2.0), query=query)

    @classmethod
    def clipped_mean(cls, *, n: int, lower: float, upper: float, query: str) -> SensitivitySpec:
        """Sensitivity of a mean after clipping every row to ``[lower, upper]``.

        With ``n`` rows clamped to a range of width ``w = upper - lower``, replacing one row
        changes the sum by at most ``w``, hence the mean by at most ``w / n``. Clipping must
        actually be applied to the data; this helper only computes the bound for it.
        """
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise DataValidationError("Row count must be a positive integer.")
        lo, hi = _finite("lower", lower), _finite("upper", upper)
        width = hi - lo
        if width < 0:
            raise DataValidationError("The upper clip bound must not be below the lower bound.")
        delta = width / n
        return cls(l1=delta, l2=delta, query=query)


@dataclass(frozen=True, slots=True)
class PrivateRelease:
    """One noisy release, carrying the calibration that produced it."""

    noisy_value: float
    noise_scale: float
    epsilon: float
    delta: float
    sensitivity: float
    mechanism: str


def _require_generator(rng: np.random.Generator) -> None:
    # Structural check rather than isinstance: controlled RNG doubles for reproducibility
    # tests are legitimate, while a random object must still be rejected.
    if not (hasattr(rng, "laplace") and hasattr(rng, "normal")):
        raise DataValidationError("A numpy Generator (or compatible test double) must supply the DP randomness.")


@dataclass(frozen=True, slots=True)
class LaplaceMechanism:
    """``epsilon``-differential privacy via Laplace noise (Dwork et al., 2006).

    For a query with global L1 sensitivity ``S`` the mechanism releases
    ``f(D) + Lap(0, S / epsilon)``, which is ``epsilon``-DP under bounded replacement.
    """

    epsilon: float

    def __post_init__(self) -> None:
        _positive("epsilon", self.epsilon)

    def noise_scale(self, spec: SensitivitySpec) -> float:
        _require_spec(spec)
        return spec.l1 / float(self.epsilon)

    def release(self, value: float, spec: SensitivitySpec, *, rng: np.random.Generator) -> PrivateRelease:
        """Release a scalar query with Laplace noise sized by ``spec.l1``."""
        observed = _finite("query value", value)
        _require_spec(spec)
        _require_generator(rng)
        scale = spec.l1 / float(self.epsilon)
        return PrivateRelease(
            noisy_value=observed + float(rng.laplace(0.0, scale)),
            noise_scale=scale,
            epsilon=float(self.epsilon),
            delta=0.0,
            sensitivity=spec.l1,
            mechanism="laplace",
        )

    def release_counts(
        self, counts: Sequence[float], spec: SensitivitySpec, *, rng: np.random.Generator,
    ) -> NDArray[np.float64]:
        """Release a disjoint histogram, clipping negative noisy counts to zero.

        The clip is post-processing of a DP release and therefore preserves the guarantee;
        it keeps a caller from publishing a negative count. Pass
        ``SensitivitySpec.histogram(...)`` rather than a hand-written value.
        """
        raw = np.asarray(counts, dtype=float)
        if raw.ndim != 1 or raw.size == 0 or not np.isfinite(raw).all() or (raw < 0).any():
            raise DataValidationError("Histogram counts must be a non-empty finite non-negative vector.")
        _require_spec(spec)
        if spec.l1 != 2.0:
            raise DataValidationError(
                "A histogram release needs the bounded-replacement L1 sensitivity of 2.",
                suggestions=["Use SensitivitySpec.histogram(...) for disjoint count histograms."],
            )
        _require_generator(rng)
        scale = spec.l1 / float(self.epsilon)
        noisy = raw + rng.laplace(0.0, scale, size=raw.size)
        return np.asarray(np.maximum(noisy, 0.0), dtype=float)


def _require_spec(spec: SensitivitySpec) -> SensitivitySpec:
    if not isinstance(spec, SensitivitySpec):
        raise DataValidationError("A SensitivitySpec is required to calibrate DP noise.")
    return spec


def analytic_gaussian_delta(epsilon: float, t: float) -> float:
    """The analytic Gaussian mechanism's privacy profile, in terms of ``t = sensitivity / sigma``.

    ``delta(t) = Phi(t/2 - epsilon/t) - exp(epsilon) * Phi(-t/2 - epsilon/t)`` is strictly
    increasing on ``t > 0``, tends to ``0`` as ``t -> 0`` (unbounded noise) and to ``1`` as
    ``t`` grows (vanishing noise). Calibration inverts it.
    """
    return float(norm.cdf(t / 2.0 - epsilon / t) - math.exp(epsilon + float(norm.logcdf(-t / 2.0 - epsilon / t))))


@dataclass(frozen=True, slots=True)
class GaussianMechanism:
    """``(epsilon, delta)``-DP via the analytic Gaussian mechanism (Balle and Wang, 2018).

    Calibration inverts the published profile ``delta(t)`` for ``t = sensitivity / sigma``
    and sets ``sigma = sensitivity / t``. Because the profile is inverted directly rather
    than through the asymptotic ``exp(-epsilon**2 / (2 sigma**2))`` approximation, the
    calibration is valid for ``epsilon >= 1`` as well. The inversion is a self-contained
    bisection; no external DP library is used.
    """

    epsilon: float
    delta: float
    _tolerance: float = field(default=1e-12, init=False, repr=False)

    def __post_init__(self) -> None:
        _positive("epsilon", self.epsilon)
        if isinstance(self.delta, bool) or not isinstance(self.delta, (int, float)) or not 0 < self.delta < 1:
            raise DataValidationError("delta must be strictly between zero and one.")

    def _t(self) -> float:
        """Return ``t = sensitivity / sigma`` whose analytic profile equals ``delta``."""
        eps, delta = float(self.epsilon), float(self.delta)
        if eps <= 0:  # pragma: no cover - guarded by __post_init__
            raise DataValidationError("epsilon must be strictly positive.")
        low, high = 0.0, max(1.0, math.sqrt(eps))
        while analytic_gaussian_delta(eps, high) < delta:
            low, high = high, high * 2.0
            if high > 1e12:  # pragma: no cover - profile tends to 1, so a finite root exists
                raise DataValidationError("The Gaussian mechanism could not be calibrated for this delta.")
        while high - low > self._tolerance * high:
            mid = 0.5 * (low + high)
            if analytic_gaussian_delta(eps, mid) < delta:
                low = mid
            else:
                high = mid
        return low

    def noise_sigma(self, spec: SensitivitySpec) -> float:
        _require_spec(spec)
        if spec.l2 <= 0:
            return 0.0
        return spec.l2 / self._t()

    def release(self, value: float, spec: SensitivitySpec, *, rng: np.random.Generator) -> PrivateRelease:
        observed = _finite("query value", value)
        _require_spec(spec)
        _require_generator(rng)
        sigma = self.noise_sigma(spec)
        noisy = observed if sigma == 0.0 else observed + float(rng.normal(0.0, sigma))
        return PrivateRelease(
            noisy_value=noisy,
            noise_scale=sigma,
            epsilon=float(self.epsilon),
            delta=float(self.delta),
            sensitivity=spec.l2,
            mechanism="gaussian",
        )


class BudgetExhaustedError(SecurityError):
    """Raised when a privacy spend would exceed the ledger's remaining budget."""

    default_error_code = "OmniForge-SEC-DP01"


@dataclass(frozen=True, slots=True)
class PrivacySpendRecord:
    """One committed privacy spend, retained for review and composition."""

    sequence: int
    mechanism: str
    epsilon: float
    delta: float
    query: str
    digest: str


@dataclass(slots=True)
class PrivacyBudgetLedger:
    """Fail-closed sequential-composition budget for a single privacy unit.

    The ledger tracks one ``(epsilon, delta)`` budget and commits basic sequential
    composition: ``epsilon_total = sum(epsilon_i)``, ``delta_total = sum(delta_i)``.
    :meth:`spend` checks *then* commits; a refused request raises
    :class:`BudgetExhaustedError` and leaves both the counters and the record list
    unchanged.

    Concurrency: check-and-commit is not atomic across threads; guard a shared ledger with
    your own lock. Durable, cross-process accounting is out of scope -- see the module
    docstring.
    """

    epsilon_total: float
    delta_total: float
    _spent_epsilon: Fraction = field(default_factory=Fraction, init=False)
    _spent_delta: Fraction = field(default_factory=Fraction, init=False)
    _records: list[PrivacySpendRecord] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        _positive("epsilon_total", self.epsilon_total)
        if (
            isinstance(self.delta_total, bool)
            or not isinstance(self.delta_total, (int, float))
            or not math.isfinite(self.delta_total)
            or not 0 <= self.delta_total < 1
        ):
            raise DataValidationError("delta_total must be at least zero and below one.")

    @property
    def spent_epsilon(self) -> float:
        return float(self._spent_epsilon)

    @property
    def spent_delta(self) -> float:
        return float(self._spent_delta)

    @property
    def remaining_epsilon(self) -> float:
        return float(Fraction(str(self.epsilon_total)) - self._spent_epsilon)

    @property
    def remaining_delta(self) -> float:
        return float(Fraction(str(self.delta_total)) - self._spent_delta)

    @property
    def records(self) -> tuple[PrivacySpendRecord, ...]:
        return tuple(self._records)

    def can_afford(self, epsilon: float, delta: float = 0.0) -> bool:
        """Report whether a spend fits, without mutating the ledger."""
        eps = _positive("epsilon", epsilon)
        if isinstance(delta, bool) or not isinstance(delta, (int, float)) or not math.isfinite(delta) or delta < 0:
            raise DataValidationError("delta must be a finite non-negative number.")
        # Exact rational arithmetic on the declared decimal amounts prevents
        # accumulated rounding and keeps epsilon and delta budgets independent.
        return (
            self._spent_epsilon + Fraction(str(eps)) <= Fraction(str(self.epsilon_total))
            and self._spent_delta + Fraction(str(delta)) <= Fraction(str(self.delta_total))
        )

    def spend(self, *, mechanism: str, epsilon: float, delta: float = 0.0, query: str = "") -> PrivacySpendRecord:
        """Commit one spend, or raise :class:`BudgetExhaustedError` without committing."""
        if not isinstance(mechanism, str) or not mechanism.strip():
            raise DataValidationError("A spend must name the mechanism that produced it.")
        if not self.can_afford(epsilon, delta):
            raise BudgetExhaustedError(
                "The requested release exceeds the remaining privacy budget.",
                suggestions=[
                    "Reduce epsilon for this release, or start a new budget with explicit reviewer sign-off.",
                ],
                context={
                    "requested_epsilon": float(epsilon),
                    "remaining_epsilon": self.remaining_epsilon,
                    "requested_delta": float(delta),
                    "remaining_delta": self.remaining_delta,
                },
            )
        payload = f"{mechanism}|{query}|{float(epsilon)!r}|{float(delta)!r}|{len(self._records)}"
        record = PrivacySpendRecord(
            sequence=len(self._records),
            mechanism=mechanism,
            epsilon=float(epsilon),
            delta=float(delta),
            query=query,
            digest=hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        )
        self._spent_epsilon += Fraction(str(epsilon))
        self._spent_delta += Fraction(str(delta))
        self._records.append(record)
        return record
