"""Numeric drift tests consistently use finite observations and expose coverage."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from omniforge.core.types import DriftStatus
from omniforge.mlops.drift import DriftDetector


def test_all_numeric_metrics_use_the_same_observed_cohort() -> None:
    reference = np.arange(20.0)
    current = np.roll(reference, 2)
    detector = DriftDetector()
    clean = detector.detect(pd.DataFrame({"value": reference}), pd.DataFrame({"value": current})).features[0]
    report = detector.detect(
        pd.DataFrame({"value": list(reference) + [np.nan, np.inf, -np.inf]}),
        pd.DataFrame({"value": list(current) + [None, "bad value", "inf"]}),
    )

    assert report.overall_status == DriftStatus.HEALTHY
    assert report.total_features == 1
    feature = report.features[0]
    for coverage in (feature.reference_coverage, feature.current_coverage):
        assert coverage is not None
        assert coverage.model_dump() == {
            "total": 23, "observed": 20, "missing_fraction": 1 / 23, "nonfinite_fraction": 2 / 23,
        }
    assert feature.psi == clean.psi == 0.0
    assert feature.js_divergence == clean.js_divergence == 0.0
    assert feature.ks_statistic == clean.ks_statistic == 0.0
    assert feature.ks_p_value == clean.ks_p_value == 1.0
    assert feature.wasserstein_distance == clean.wasserstein_distance == 0.0


@pytest.mark.parametrize(
    ("bad_values", "reason"),
    [([np.inf] * 10, "insufficient_finite_samples"), ([1.0] * 5 + [np.nan] * 5, "material_exclusion")],
)
def test_unavailable_numeric_features_do_not_count_as_drift_or_healthy(
    bad_values: list[float], reason: str,
) -> None:
    reference = pd.DataFrame({"healthy": np.arange(10.0), "affected": np.ones(10)})
    report = DriftDetector().detect(reference, reference.assign(affected=bad_values))
    assert report.overall_status == DriftStatus.UNKNOWN
    assert report.total_features == 2
    assert report.assessed_feature_count == 1
    assert report.unavailable_feature_count == 1
    assert report.drifted_feature_count == 0
    feature = report.features[1]
    assert feature.status == DriftStatus.UNKNOWN
    assert feature.unavailable_reason == reason
    assert feature.psi is feature.ks_p_value is feature.js_divergence is feature.wasserstein_distance is None
    assert feature.current_coverage is not None
    assert feature.current_coverage.observed == (0 if reason == "insufficient_finite_samples" else 5)


def test_unavailable_cohort_does_not_erase_confirmed_drift_from_other_feature() -> None:
    reference = pd.DataFrame({"shifted": np.zeros(10), "affected": np.ones(10)})
    report = DriftDetector().detect(reference, reference.assign(shifted=5.0, affected=np.inf))
    assert report.overall_status == DriftStatus.CRITICAL
    assert report.total_features == 2
    assert report.assessed_feature_count == report.drifted_feature_count == report.unavailable_feature_count == 1
    assert report.drifted_feature_ratio == 1.0


def test_direct_metrics_report_no_estimate_without_finite_observations() -> None:
    reference = np.arange(5.0)
    current = np.array([np.inf, np.nan])
    assert np.isnan(DriftDetector.compute_psi(reference, current))
    assert np.isnan(DriftDetector.compute_jensen_shannon_divergence(reference, current))


def test_root_cause_report_preserves_unavailable_coverage() -> None:
    from omniforge.mlops.root_cause import DriftRootCauseAnalyzer

    reference = pd.DataFrame({"affected": np.ones(10)})
    report = DriftRootCauseAnalyzer().analyze(reference, reference.assign(affected=np.inf))

    assert report.overall_status == DriftStatus.UNKNOWN
    assert report.root_causes == []
    assert "finite coverage" in report.remediation_prescriptions[0]
    feature = report.drifted_features[0]
    assert feature.psi is None
    assert feature.unavailable_reason == "insufficient_finite_samples"
    assert feature.current_coverage is not None
    assert feature.current_coverage.nonfinite_fraction == 1.0
