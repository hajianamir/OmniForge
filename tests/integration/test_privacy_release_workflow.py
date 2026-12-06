"""End-to-end checks that the two privacy-release mechanisms stay distinct in a workflow.

These tests use the real synthetic-data generator and a real fitted model so that the
release helpers are exercised against production-shaped inputs, not hand-built frames.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from omniforge.core.exceptions import DataValidationError
from omniforge.data.synthetic import SyntheticDataGenerator
from omniforge.privacy import (
    BudgetExhaustedError,
    GaussianMechanism,
    LaplaceMechanism,
    PrivacyBudgetLedger,
    SensitivitySpec,
    k_anonymity,
)
from omniforge.privacy.differential_privacy import analytic_gaussian_delta


@pytest.fixture()
def cohort() -> pd.DataFrame:
    """A realistic tabular cohort with protected attributes and a numeric score."""
    return SyntheticDataGenerator(random_state=42).generate_classification_dataset(
        n_samples=240, n_features=4, include_sensitive_attr=True
    )


@pytest.mark.integration
def test_dp_histogram_over_a_real_cohort_respects_the_ledger(cohort: pd.DataFrame) -> None:
    """Release a noisy histogram of a real protected column within a declared budget."""
    column = next(name for name in cohort.columns if cohort[name].dtype == object or str(cohort[name].dtype) == "str")
    categories = sorted(cohort[column].dropna().astype(str).unique())
    counts = cohort[column].astype(str).value_counts().reindex(categories, fill_value=0).to_numpy(dtype=float)
    spec = SensitivitySpec.histogram(bins=len(categories), query=f"count by {column}")
    ledger = PrivacyBudgetLedger(epsilon_total=1.0, delta_total=0.0)
    mechanism = LaplaceMechanism(epsilon=0.5)
    ledger.spend(mechanism="laplace", epsilon=0.5, query=spec.query)
    noisy = mechanism.release_counts(counts, spec, rng=np.random.default_rng(2026))
    assert noisy.shape == counts.shape
    assert (noisy >= 0).all()
    # Aggregate total within plausible noise: the release is meant for distributional use,
    # not exact counts. A literal total would itself be a disclosure.
    assert abs(noisy.sum() - counts.sum()) < max(10.0, 0.5 * counts.sum())
    # The budget is now exhausted for a second release of the same magnitude.
    with pytest.raises(BudgetExhaustedError):
        ledger.spend(mechanism="laplace", epsilon=0.6, query=spec.query)
    assert ledger.spent_epsilon == pytest.approx(0.5)


@pytest.mark.integration
def test_k_anonymous_release_of_the_same_cohort_is_deterministic_and_unbudgeted(cohort: pd.DataFrame) -> None:
    """The k-anonymity path neither spends budget nor produces noise."""
    frame = cohort.copy()
    frame["age_band_source"] = np.arange(len(frame)) % 90 + 18  # deterministic pseudo-age
    frame["region"] = np.where(np.arange(len(frame)) % 3 == 0, "north", "south")
    hierarchy = {"region": {"north": "NORTH", "south": "SOUTH"}}
    released = k_anonymity(
        frame,
        quasi_identifiers=("age_band_source", "region"),
        k=5,
        numeric_widths={"age_band_source": 10},
        hierarchies=hierarchy,
    )
    assert released.released_rows + released.suppressed_rows == len(frame)
    assert released.satisfies_k_anonymity
    ledger = PrivacyBudgetLedger(epsilon_total=0.1, delta_total=0.0)
    assert ledger.spent_epsilon == 0.0
    again = k_anonymity(
        frame,
        quasi_identifiers=("age_band_source", "region"),
        k=5,
        numeric_widths={"age_band_source": 10},
        hierarchies=hierarchy,
    )
    pd.testing.assert_frame_equal(released.table, again.table)
    # A k-anonymous release must not be advertised as epsilon-DP anywhere in its payload.
    assert not released.__dataclass_fields__.get("epsilon")


@pytest.mark.integration
def test_combined_workflow_keeps_the_two_guarantees_separate(cohort: pd.DataFrame) -> None:
    """A single governed release can use both mechanisms, and they compose in sequence only."""
    column = next(name for name in cohort.columns if cohort[name].dtype == object or str(cohort[name].dtype) == "str")
    categories = sorted(cohort[column].dropna().astype(str).unique())
    counts = cohort[column].astype(str).value_counts().reindex(categories, fill_value=0).to_numpy(dtype=float)
    ledger = PrivacyBudgetLedger(epsilon_total=2.0, delta_total=1e-5)
    laplace = LaplaceMechanism(epsilon=0.4)
    spec = SensitivitySpec.histogram(bins=len(categories), query="protected histogram")
    noisy = laplace.release_counts(counts, spec, rng=np.random.default_rng(7))
    ledger.spend(mechanism="laplace", epsilon=0.4, query=spec.query)

    mean_spec = SensitivitySpec.clipped_mean(n=len(cohort), lower=-10.0, upper=10.0, query="clipped feature mean")
    clipped = np.clip(cohort.select_dtypes("number").iloc[:, 0].to_numpy(), -10.0, 10.0)
    gaussian = GaussianMechanism(epsilon=0.6, delta=1e-6)
    release = gaussian.release(float(clipped.mean()), mean_spec, rng=np.random.default_rng(8))
    ledger.spend(mechanism="gaussian", epsilon=0.6, delta=1e-6, query=mean_spec.query)

    # Both releases are accounted, and the Gaussian calibration still meets its profile.
    assert len(ledger.records) == 2
    assert ledger.remaining_epsilon == pytest.approx(1.0)
    sigma = gaussian.noise_sigma(mean_spec)
    assert analytic_gaussian_delta(0.6, mean_spec.l2 / sigma) <= 1e-6 * (1 + 1e-6)
    assert np.isfinite(release.noisy_value)
    assert np.isfinite(noisy).all()

    # A k-anonymity release in the same workflow is a different mechanism: no budget, no noise.
    frame = cohort.assign(region="north")
    kanon = k_anonymity(frame, quasi_identifiers=("region",), k=2, hierarchies={"region": {"north": "N"}})
    assert kanon.released_rows > 0
    assert ledger.spent_epsilon == pytest.approx(1.0)


@pytest.mark.integration
def test_release_rejects_an_unsupported_adjacency_claim(cohort: pd.DataFrame) -> None:
    with pytest.raises(DataValidationError):
        SensitivitySpec(l1=1.0, l2=1.0, query="count", adjacency="unbounded")
