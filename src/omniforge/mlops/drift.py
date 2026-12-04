"""Evidently-style Data, Prediction, and Concept Drift Detection (PSI, KS, Wasserstein, JS, Chi2, Page-Hinkley)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from scipy import stats

from omniforge.core.exceptions import DataValidationError
from omniforge.core.logging import get_logger
from omniforge.core.types import DriftStatus

logger = get_logger(__name__)


class NumericDriftCoverage(BaseModel):
    """Coverage of the finite numeric cohort used for drift comparisons."""

    total: int
    observed: int
    missing_fraction: float | None
    nonfinite_fraction: float | None = Field(
        description="Fraction of all rows with infinite or unparseable nonmissing values."
    )


class CategoricalDriftCoverage(BaseModel):
    """Coverage of observed category values; missing rows are not categories."""

    total: int
    observed: int
    missing_fraction: float | None


def _numeric_drift_cohort(series: pd.Series) -> tuple[np.ndarray, NumericDriftCoverage]:
    missing = series.isna().to_numpy()
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    observed = values[np.isfinite(values)]
    total = len(values)
    missing_count = int(missing.sum())
    return observed, NumericDriftCoverage(
        total=total,
        observed=len(observed),
        missing_fraction=missing_count / total if total else None,
        nonfinite_fraction=(total - len(observed) - missing_count) / total if total else None,
    )


class FeatureDriftResult(BaseModel):
    """Drift diagnostic metrics for an individual feature."""

    column: str
    dtype: str
    status: DriftStatus
    reference_coverage: NumericDriftCoverage | CategoricalDriftCoverage | None = None
    current_coverage: NumericDriftCoverage | CategoricalDriftCoverage | None = None
    unavailable_reason: Literal["insufficient_finite_samples", "insufficient_observed_samples", "material_exclusion", "nonfinite_metric", "unsupported_category_values"] | None = None
    psi: float | None = None
    ks_statistic: float | None = None
    ks_p_value: float | None = None
    wasserstein_distance: float | None = None
    js_divergence: float | None = None
    chi2_p_value: float | None = None
    chi2_unavailable_reason: Literal["single_level", "sparse_expected_counts"] | None = None
    chi2_min_expected_count: float | None = None


class DriftReport(BaseModel):
    """Dataset-level drift evaluation across all monitored columns."""

    overall_status: DriftStatus
    drifted_feature_count: int
    total_features: int = Field(description="Number of reported features, including unavailable assessments.")
    drifted_feature_ratio: float
    assessed_feature_count: int = Field(default=0, description="Denominator for the drifted feature ratio.")
    unavailable_feature_count: int = 0
    max_numeric_excluded_fraction: float = 0.2
    max_categorical_missing_fraction: float = 0.2
    features: list[FeatureDriftResult] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    evaluated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class DriftDetector:
    """Computes Population Stability Index (PSI), KS, Wasserstein, JS Divergence, Chi2, and Concept Drift."""

    def __init__(
        self,
        *,
        psi_warning: float = 0.10,
        psi_critical: float = 0.25,
        ks_alpha: float = 0.05,
        n_bins: int = 10,
        max_numeric_excluded_fraction: float = 0.2,
        max_categorical_missing_fraction: float = 0.2,
    ) -> None:
        self.psi_warning = psi_warning
        self.psi_critical = psi_critical
        self.ks_alpha = ks_alpha
        self.n_bins = max(4, int(n_bins))
        if not 0 <= max_numeric_excluded_fraction < 1:
            raise DataValidationError("max_numeric_excluded_fraction must be in [0, 1).")
        self.max_numeric_excluded_fraction = max_numeric_excluded_fraction
        if not 0 <= max_categorical_missing_fraction < 1:
            raise DataValidationError("max_categorical_missing_fraction must be in [0, 1).")
        self.max_categorical_missing_fraction = max_categorical_missing_fraction

    def detect(self, reference_df: pd.DataFrame, current_df: pd.DataFrame) -> DriftReport:
        """Compare shared columns. Numeric metrics use only finite observations.

        A numeric assessment requires at least five finite values on each side
        and an excluded fraction within the configured tolerance on both sides.
        """
        shared_cols = [c for c in reference_df.columns if c in current_df.columns]
        feature_results: list[FeatureDriftResult] = []

        for col in shared_cols:
            ref_s, cur_s = reference_df[col], current_df[col]
            if pd.api.types.is_numeric_dtype(ref_s) and not pd.api.types.is_bool_dtype(ref_s):
                r_vals, ref_coverage = _numeric_drift_cohort(ref_s)
                c_vals, cur_coverage = _numeric_drift_cohort(cur_s)
                feature = FeatureDriftResult(
                    column=str(col),
                    dtype=str(ref_s.dtype),
                    status=DriftStatus.UNKNOWN,
                    reference_coverage=ref_coverage,
                    current_coverage=cur_coverage,
                )
                feature_results.append(feature)
                if len(r_vals) < 5 or len(c_vals) < 5:
                    feature.unavailable_reason = "insufficient_finite_samples"
                    continue
                if any(
                    (coverage.total - coverage.observed) / coverage.total > self.max_numeric_excluded_fraction
                    for coverage in (ref_coverage, cur_coverage)
                ):
                    feature.unavailable_reason = "material_exclusion"
                    continue

                psi = self.compute_psi(r_vals, c_vals, n_bins=self.n_bins)
                ks_res = stats.ks_2samp(r_vals, c_vals)
                w_dist = float(stats.wasserstein_distance(r_vals, c_vals))
                js_div = self._compute_js_numeric(r_vals, c_vals, n_bins=self.n_bins)
                if not np.isfinite([psi, ks_res.statistic, ks_res.pvalue, w_dist, js_div]).all():
                    feature.unavailable_reason = "nonfinite_metric"
                    continue

                if psi >= self.psi_critical:
                    status = DriftStatus.CRITICAL
                elif psi >= self.psi_warning or float(ks_res.pvalue) < self.ks_alpha:
                    status = DriftStatus.WARNING
                else:
                    status = DriftStatus.HEALTHY

                feature.status = status
                feature.psi = round(psi, 6)
                feature.ks_statistic = round(float(ks_res.statistic), 6)
                feature.ks_p_value = round(float(ks_res.pvalue), 6)
                feature.wasserstein_distance = round(w_dist, 6)
                feature.js_divergence = round(js_div, 6)
            else:
                ref_total, cur_total = len(ref_s), len(cur_s)
                dtype = str(ref_s.dtype)
                ref_s, cur_s = ref_s.dropna(), cur_s.dropna()
                ref_missing = (ref_total - len(ref_s)) / ref_total if ref_total else None
                cur_missing = (cur_total - len(cur_s)) / cur_total if cur_total else None
                feature = FeatureDriftResult(
                    column=str(col), dtype=dtype, status=DriftStatus.UNKNOWN,
                    reference_coverage=CategoricalDriftCoverage(total=ref_total, observed=len(ref_s), missing_fraction=ref_missing),
                    current_coverage=CategoricalDriftCoverage(total=cur_total, observed=len(cur_s), missing_fraction=cur_missing),
                )
                feature_results.append(feature)
                if len(ref_s) < 5 or len(cur_s) < 5:
                    feature.unavailable_reason = "insufficient_observed_samples"
                    continue
                if any(frac is not None and frac > self.max_categorical_missing_fraction for frac in (ref_missing, cur_missing)):
                    feature.unavailable_reason = "material_exclusion"
                    continue
                # Pool the actual observed values, preserving category equality
                # instead of conflating values with the same display string.
                pooled = np.concatenate([ref_s.to_numpy(dtype=object), cur_s.to_numpy(dtype=object)])
                try:
                    codes, support = pd.factorize(pooled, sort=False)
                except TypeError:
                    feature.unavailable_reason = "unsupported_category_values"
                    continue
                cont = np.stack([
                    np.bincount(codes[:len(ref_s)], minlength=len(support)),
                    np.bincount(codes[len(ref_s):], minlength=len(support)),
                ])
                r_freq = cont[0] / len(ref_s)
                c_freq = cont[1] / len(cur_s)
                p_ref = np.clip(r_freq, 1e-6, 1.0)
                p_cur = np.clip(c_freq, 1e-6, 1.0)
                p_ref /= p_ref.sum()
                p_cur /= p_cur.sum()
                psi = float(max(0.0, np.sum((p_cur - p_ref) * np.log(p_cur / p_ref))))
                # Lin (1991, IEEE Trans. Inf. Theory 37:145-151) base-2 categorical JSD in [0, 1]
                r_prob = r_freq / max(float(r_freq.sum()), 1e-12)
                c_prob = c_freq / max(float(c_freq.sum()), 1e-12)
                m_prob = 0.5 * (r_prob + c_prob)
                r_nz = r_prob > 0.0
                c_nz = c_prob > 0.0
                kl_rm = float(np.sum(r_prob[r_nz] * np.log2(r_prob[r_nz] / m_prob[r_nz])))
                kl_cm = float(np.sum(c_prob[c_nz] * np.log2(c_prob[c_nz] / m_prob[c_nz])))
                js_cat = float(np.clip(0.5 * (kl_rm + kl_cm), 0.0, 1.0))
                # The asymptotic p-value is disclosed only where all expected
                # cell counts meet the conservative minimum of five. PSI and
                # JSD are descriptive and remain available for sparse support.
                p_val = None
                if cont.shape[1] < 2:
                    feature.chi2_unavailable_reason = "single_level"
                else:
                    expected = np.outer(cont.sum(axis=1), cont.sum(axis=0)) / cont.sum()
                    feature.chi2_min_expected_count = float(expected.min())
                    if feature.chi2_min_expected_count < 5.0:
                        feature.chi2_unavailable_reason = "sparse_expected_counts"
                    else:
                        _, p_val, _, _ = stats.chi2_contingency(cont, correction=True)
                        feature.chi2_p_value = round(float(p_val), 6)
                if psi >= self.psi_critical:
                    feature.status = DriftStatus.CRITICAL
                elif psi >= self.psi_warning or (p_val is not None and p_val < self.ks_alpha):
                    feature.status = DriftStatus.WARNING
                else:
                    feature.status = DriftStatus.HEALTHY
                feature.psi = round(psi, 6)
                feature.js_divergence = round(js_cat, 6)

        unavailable = [f for f in feature_results if f.status == DriftStatus.UNKNOWN]
        drifted = [f for f in feature_results if f.status in (DriftStatus.WARNING, DriftStatus.CRITICAL)]
        critical = [f for f in feature_results if f.status == DriftStatus.CRITICAL]
        assessed_count = len(feature_results) - len(unavailable)
        ratio = len(drifted) / max(assessed_count, 1)

        if assessed_count == 0:
            overall = DriftStatus.UNKNOWN
        elif critical or ratio >= 0.4:
            overall = DriftStatus.CRITICAL
        elif drifted:
            overall = DriftStatus.WARNING
        elif unavailable:
            overall = DriftStatus.UNKNOWN
        else:
            overall = DriftStatus.HEALTHY

        recs: list[str] = []
        if unavailable:
            recs.append(
                f"Drift unavailable for {[f.column for f in unavailable]}. "
                "Review observed or finite coverage and the reason for each feature."
            )
        if overall == DriftStatus.UNKNOWN and not unavailable:
            recs.append("Insufficient shared columns or valid samples (>= 5) to evaluate drift.")
        elif overall == DriftStatus.CRITICAL:
            recs.append(
                f"Critical drift detected in {[f.column for f in critical] or [f.column for f in drifted[:5]]}. Trigger continuous retraining."
            )
        elif overall == DriftStatus.WARNING:
            recs.append("Moderate distribution shift detected. Increase monitoring frequency and inspect upstream feeds.")
        elif overall == DriftStatus.HEALTHY:
            recs.append("No statistically material distribution drift detected.")

        logger.info("drift_evaluated", status=overall.value, drifted=len(drifted), total=len(feature_results))
        return DriftReport(
            overall_status=overall,
            drifted_feature_count=len(drifted),
            total_features=len(feature_results),
            assessed_feature_count=assessed_count,
            unavailable_feature_count=len(unavailable),
            max_numeric_excluded_fraction=self.max_numeric_excluded_fraction,
            max_categorical_missing_fraction=self.max_categorical_missing_fraction,
            drifted_feature_ratio=round(ratio, 4),
            features=feature_results,
            recommendations=recs,
        )

    @staticmethod
    def compute_jensen_shannon_divergence(
        reference: np.ndarray,
        current: np.ndarray,
        n_bins: int = 10,
    ) -> float:
        """Compute Lin (1991) base-2 Jensen-Shannon Divergence in ``[0, 1]`` using quantile bins. An empty finite cohort yields NaN."""
        ref = np.asarray(reference, dtype=float).ravel()
        cur = np.asarray(current, dtype=float).ravel()
        ref = ref[np.isfinite(ref)]
        cur = cur[np.isfinite(cur)]
        if len(ref) == 0 or len(cur) == 0:
            return float("nan")
        combined = np.concatenate([ref, cur])
        quantiles = np.linspace(0.0, 1.0, max(2, int(n_bins)) + 1)
        edges = np.unique(np.quantile(combined, quantiles))
        if len(edges) < 2:
            return 0.0
        if len(edges) == 2:
            mid = 0.5 * (float(edges[0]) + float(edges[1]))
            edges = np.array([-np.inf, mid, np.inf], dtype=float)
        else:
            edges[0] = -np.inf
            edges[-1] = np.inf
        ref_counts, _ = np.histogram(ref, bins=edges)
        cur_counts, _ = np.histogram(cur, bins=edges)
        p = ref_counts.astype(float) / max(float(ref_counts.sum()), 1.0)
        q = cur_counts.astype(float) / max(float(cur_counts.sum()), 1.0)
        m = 0.5 * (p + q)
        p_nz = p > 0.0
        q_nz = q > 0.0
        kl_pm = float(np.sum(p[p_nz] * np.log2(p[p_nz] / m[p_nz])))
        kl_qm = float(np.sum(q[q_nz] * np.log2(q[q_nz] / m[q_nz])))
        return float(np.clip(0.5 * (kl_pm + kl_qm), 0.0, 1.0))

    @staticmethod
    def compute_psi(reference: np.ndarray, current: np.ndarray, n_bins: int = 10) -> float:
        """Compute Population Stability Index (PSI) with open outer bins, binary/constant support, and normalized probabilities. An empty finite cohort yields NaN."""
        ref = np.asarray(reference, dtype=float).ravel()
        cur = np.asarray(current, dtype=float).ravel()
        ref = ref[np.isfinite(ref)]
        cur = cur[np.isfinite(cur)]
        if len(ref) == 0 or len(cur) == 0:
            return float("nan")

        uniq_ref = np.unique(ref)
        if len(uniq_ref) == 1:
            # Constant reference distribution: compare mass at constant value vs shifted values
            c0 = float(uniq_ref[0])
            cur_match = float(np.mean(np.isclose(cur, c0, rtol=1e-9, atol=1e-12)))
            ref_p = np.array([1.0, 1e-6], dtype=float)
            cur_p = np.array([max(cur_match, 1e-6), max(1.0 - cur_match, 1e-6)], dtype=float)
            ref_p /= ref_p.sum()
            cur_p /= cur_p.sum()
            return float(max(0.0, np.sum((cur_p - ref_p) * np.log(cur_p / ref_p))))

        quantiles = np.linspace(0.0, 1.0, max(2, int(n_bins)) + 1)
        edges = np.unique(np.quantile(ref, quantiles))
        if len(edges) == 2:
            # Binary / two-value numeric feature: split cleanly at midpoint so shifts are detected
            mid = 0.5 * (float(edges[0]) + float(edges[1]))
            edges = np.array([-np.inf, mid, np.inf], dtype=float)
        else:
            edges[0] = -np.inf
            edges[-1] = np.inf

        ref_hist, _ = np.histogram(ref, bins=edges)
        cur_hist, _ = np.histogram(cur, bins=edges)
        ref_p = np.clip(ref_hist / float(len(ref)), 1e-6, 1.0)
        cur_p = np.clip(cur_hist / float(len(cur)), 1e-6, 1.0)
        # Renormalize after epsilon floor so both distributions strictly sum to 1 (non-negative divergence)
        ref_p /= ref_p.sum()
        cur_p /= cur_p.sum()
        return float(max(0.0, np.sum((cur_p - ref_p) * np.log(cur_p / ref_p))))

    @staticmethod
    def _compute_js_numeric(reference: np.ndarray, current: np.ndarray, n_bins: int = 10) -> float:
        """Delegate to canonical Lin (1991) base-2 quantile-binned Jensen-Shannon Divergence in [0, 1]."""
        return DriftDetector.compute_jensen_shannon_divergence(reference, current, n_bins=n_bins)

    @staticmethod
    def detect_concept_drift_page_hinkley(
        error_stream: list[float] | np.ndarray,
        *,
        delta: float = 0.005,
        threshold: float = 5.0,
        alpha: float = 1.0,
        min_instances: int = 10,
        mode: Literal["up", "down", "both"] = "up",
    ) -> dict[str, Any]:
        """Run sequential Page-Hinkley change-point test (Page 1954; Gama et al. 2014; River).

        Resets the running mean, sample counter, and cumulative extrema upon each detected
        change-point so a single regime shift does not cause cascading false alarms.
        """
        errors = np.asarray(error_stream, dtype=float).ravel()
        alpha_f = float(np.clip(alpha, 0.9, 1.0))
        min_n = max(1, int(min_instances))

        sample_count = 0
        mean_err = 0.0
        cum_up = 0.0
        min_cum_up = 0.0
        cum_down = 0.0
        max_cum_down = 0.0
        drift_points: list[int] = []
        drift_directions: list[str] = []

        for idx, val in enumerate(errors):
            if not np.isfinite(val):
                continue
            sample_count += 1
            mean_err += (float(val) - mean_err) / float(sample_count)

            # Upward mean shift monitor: m_t = alpha * m_{t-1} + (x_t - x_bar_t - delta), PH_t = m_t - min(m)
            cum_up = alpha_f * cum_up + (float(val) - mean_err - delta)
            min_cum_up = min(min_cum_up, cum_up)
            ph_up = cum_up - min_cum_up

            # Downward mean shift monitor: d_t = alpha * d_{t-1} + (x_t - x_bar_t + delta), PH_down = max(d) - d_t
            cum_down = alpha_f * cum_down + (float(val) - mean_err + delta)
            max_cum_down = max(max_cum_down, cum_down)
            ph_down = max_cum_down - cum_down

            if sample_count < min_n:
                continue

            triggered_up = mode in ("up", "both") and ph_up > threshold
            triggered_down = mode in ("down", "both") and ph_down > threshold
            if triggered_up or triggered_down:
                drift_points.append(idx)
                drift_directions.append("up" if triggered_up else "down")
                # Full state reset (mean, counter, extrema) after confirmed regime change
                sample_count = 0
                mean_err = 0.0
                cum_up = 0.0
                min_cum_up = 0.0
                cum_down = 0.0
                max_cum_down = 0.0

        return {
            "drift_detected": len(drift_points) > 0,
            "drift_indices": drift_points,
            "drift_directions": drift_directions,
            "n_observations": len(errors),
        }

    @staticmethod
    def detect_concept_drift_adwin(
        stream: np.ndarray | list[float],
        delta: float = 0.002,
        min_window_length: int = 10,
    ) -> dict[str, Any]:
        """Detect mean shifts with a variance-sensitive ADWIN2-style cutoff.

        Uses all admissible cuts rather than a bucket approximation. The window's
        observed range scales only the linear term. Without a known bound on the
        stream, ``delta`` tunes sensitivity, not a guaranteed false-alarm rate.
        Indices refer to the stream after removing non-finite observations.
        """
        if not 0.0 < delta < 1.0 or min_window_length < 2:
            raise DataValidationError(
                "ADWIN requires 0 < delta < 1 and min_window_length >= 2.",
                suggestions=["Use delta=0.002 and at least two observations on each side of a cut."],
            )
        arr = np.asarray(stream, dtype=float).ravel()
        arr = arr[np.isfinite(arr)]
        start = 0
        drift_indices: list[int] = []
        for idx in range(2 * min_window_length - 1, len(arr)):
            n = idx + 1 - start
            if n < 2 * min_window_length:
                continue
            window = arr[start:idx + 1]
            # Normalize before taking differences to avoid overflow and make
            # decisions independent of positive/negative changes of units.
            scale = float(np.max(np.abs(window)))
            if scale == 0.0:
                continue
            centered = window / scale
            centered -= centered[0]
            span = float(np.ptp(centered))
            if span == 0.0:
                continue
            prefix = np.cumsum(centered)
            cuts = np.arange(min_window_length, n - min_window_length + 1)
            sums = prefix[cuts - 1]
            mean_diff = np.abs(sums / cuts - (prefix[-1] - sums) / (n - cuts))
            inv_m = 1.0 / cuts + 1.0 / (n - cuts)
            log_term = np.log(2.0 * np.log(n)) - np.log(delta)
            cutoff = np.sqrt(2.0 * np.var(centered) * log_term * inv_m) + (2.0 / 3.0) * span * log_term * inv_m
            excess = mean_diff - cutoff
            best = int(np.argmax(excess))
            if excess[best] > 0.0:
                drift_indices.append(idx)
                start += int(cuts[best])

        return {
            "drift_detected": bool(drift_indices),
            "drift_indices": drift_indices,
            "n_observations": int(len(arr)),
            "final_window_size": int(len(arr) - start),
        }
