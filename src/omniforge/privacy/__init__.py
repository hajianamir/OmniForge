"""Governed privacy-release SDK: differentially private mechanisms and k-anonymity releases.

The two families here are deliberately separate mechanisms with separate guarantees:

* :mod:`omniforge.privacy.differential_privacy` implements noise-addition mechanisms
  (:class:`~omniforge.privacy.differential_privacy.LaplaceMechanism` and
  :class:`~omniforge.privacy.differential_privacy.GaussianMechanism`) that satisfy
  ``(epsilon, delta)``-differential privacy under a documented privacy unit (bounded
  replacement of one row), plus a fail-closed :class:`PrivacyBudgetLedger` that refuses
  spending once the total budget is exhausted.
* :mod:`omniforge.privacy.k_anonymity` implements ``k``-anonymity by quasi-identifier
  generalization and small-class suppression. ``k``-anonymity is *not* a differential
  privacy guarantee: it bounds the size of equivalence classes, not the adversary's
  Bayesian posterior. Do not treat a ``k``-anonymous release as private under ``epsilon``.
"""

from omniforge.privacy.differential_privacy import (
    BudgetExhaustedError,
    GaussianMechanism,
    LaplaceMechanism,
    PrivacyBudgetLedger,
    PrivacySpendRecord,
    PrivacyUnit,
    SensitivitySpec,
)
from omniforge.privacy.k_anonymity import (
    KAnonymityResult,
    generalize_and_suppress,
    k_anonymity,
)

__all__ = [
    "BudgetExhaustedError",
    "GaussianMechanism",
    "KAnonymityResult",
    "LaplaceMechanism",
    "PrivacyBudgetLedger",
    "PrivacySpendRecord",
    "PrivacyUnit",
    "SensitivitySpec",
    "generalize_and_suppress",
    "k_anonymity",
]
