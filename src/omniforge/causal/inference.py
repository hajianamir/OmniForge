"""Enterprise Causal Inference Engine: IPW, AIPW, PSM, DML, IV-2SLS, DiD, CATE Uplift, and Refutation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from scipy.stats import norm
from scipy.stats import t as student_t
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from omniforge.core.exceptions import CausalInferenceError
from omniforge.core.logging import get_logger

logger = get_logger(__name__)
_PROPENSITY_CLIP_BOUNDS = (0.05, 0.95)


class CausalEffectResult(BaseModel):
    """Structured result of causal treatment effect estimation and refutation tests."""

    method: str
    ate: float
    std_error: float
    ci_lower: float
    ci_upper: float
    p_value: float
    n_treated: int
    n_control: int
    cate_summary: dict[str, float] = Field(default_factory=dict)
    refutations: dict[str, Any] = Field(default_factory=dict)
    details: dict[str, Any] = Field(default_factory=dict)


class CausalInferenceEngine:
    """Comprehensive causal effect estimation, CATE uplift modeling, and refutation suite."""

    _BINARY_METHODS = frozenset({"aipw", "ipw", "psm", "t_learner", "s_learner", "x_learner"})
    _SUPPORTED_METHODS = _BINARY_METHODS | {"dml", "iv_2sls"}

    def __init__(self, random_seed: int = 42, bootstrap_rounds: int = 40) -> None:
        self.random_seed = random_seed
        self.bootstrap_rounds = max(10, int(bootstrap_rounds))

    def estimate_ate(
        self,
        df: pd.DataFrame,
        *,
        treatment_col: str,
        outcome_col: str,
        confounders: list[str],
        method: str = "aipw",
        instrument_col: str | None = None,
        run_refutations: bool = True,
    ) -> CausalEffectResult:
        """Estimate Average Treatment Effect (ATE) and optionally run DoWhy-style refutation checks.

        Supported methods: ``aipw`` (Doubly Robust), ``ipw``, ``psm``, ``dml``, ``iv_2sls``,
        ``t_learner``, ``s_learner``, ``x_learner``. Binary methods require observed
        0/1 coding, both arms among complete cases, and overlapping estimated
        propensity ranges. DML and IV-2SLS accept finite numeric treatment
        with variation among complete cases and estimate a per-unit coefficient.
        """
        est_method = method.lower()
        if est_method not in self._SUPPORTED_METHODS:
            raise CausalInferenceError(
                f"Unsupported causal estimation method '{method}'. Supported: {sorted(self._SUPPORTED_METHODS)}"
            )
        if treatment_col == outcome_col:
            raise CausalInferenceError("treatment_col and outcome_col must be distinct columns.")
        if est_method == "iv_2sls" and not instrument_col:
            raise CausalInferenceError("Method 'iv_2sls' requires 'instrument_col'.")
        if instrument_col is not None and est_method != "iv_2sls":
            raise CausalInferenceError("The instrument is used only by method 'iv_2sls'.")
        if instrument_col in (treatment_col, outcome_col):
            raise CausalInferenceError("The instrument must be distinct from the treatment and outcome.")
        dedup_confounders = list(dict.fromkeys(confounders))
        forbidden = {treatment_col, outcome_col}
        if instrument_col:
            forbidden.add(instrument_col)
        overlap = [c for c in dedup_confounders if c in forbidden]
        if overlap:
            raise CausalInferenceError(
                f"Confounders cannot include treatment, outcome, or instrument columns: {overlap}"
            )

        required = list(dict.fromkeys([treatment_col, outcome_col, *dedup_confounders]))
        if instrument_col and instrument_col not in required:
            required.append(instrument_col)
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise CausalInferenceError(f"Missing required columns for causal estimation: {missing}")

        binary_method = est_method in self._BINARY_METHODS
        if binary_method:
            # Check observed coding before complete-case filtering can hide a third arm.
            observed = pd.to_numeric(df[treatment_col].dropna(), errors="coerce")
            if pd.api.types.is_complex_dtype(observed.dtype) or not observed.isin([0, 1]).all():
                raise CausalInferenceError(
                    f"Method '{est_method}' requires binary treatment coded 0 (control) and 1 (treated).",
                    suggestions=["Select a 0/1 treatment column for the intended two-arm contrast."],
                )
        else:
            self._finite_numeric(df[treatment_col].dropna(), "Treatment")

        work = df[required].dropna().copy()
        if len(work) < 20:
            raise CausalInferenceError("At least 20 complete observations are required for causal inference.")

        T = self._finite_numeric(work[treatment_col], "Treatment")
        n_treated = int(np.sum(T == 1))
        n_control = int(np.sum(T == 0))
        if binary_method and (n_treated < 2 or n_control < 2):
            raise CausalInferenceError(
                f"Method '{est_method}' requires at least 2 treated (T=1) and 2 control (T=0) complete observations.",
                suggestions=["Check that both treatment arms have enough rows with all required values."],
            )
        if not binary_method and np.min(T) == np.max(T):
            raise CausalInferenceError(
                f"Method '{est_method}' requires variation in treatment among complete observations."
            )

        if dedup_confounders:
            X_df = pd.get_dummies(work[dedup_confounders], drop_first=True, dtype=float)
            if any(pd.api.types.is_complex_dtype(dtype) for dtype in X_df.dtypes):
                raise CausalInferenceError("Numeric confounder values must be finite real numbers.")
            X = X_df.to_numpy(dtype=float)
            if not np.isfinite(X).all():
                raise CausalInferenceError(
                    "Numeric confounder values must be finite among complete observations.",
                    suggestions=["Clean infinite confounder values before estimation."],
                )
        else:
            X = np.empty((len(work), 0), dtype=float)
        Y = self._finite_numeric(work[outcome_col], "Outcome")
        Z = self._finite_numeric(work[instrument_col], "Instrument") if instrument_col else None
        treatment_overlap = self._binary_overlap(X, T) if binary_method else None

        ate, cate, extra, analytic_se = self._dispatch_estimator(est_method, X, T, Y, Z)
        if not np.isfinite(ate):
            raise CausalInferenceError("The causal estimator returned a non-finite effect.")

        # Use theoretically valid closed-form variance estimators when available:
        # - PSM: Abadie & Imbens (2006/2008) analytical matching variance (bootstrap is formally inconsistent for NN matching)
        # - AIPW: Robins-Rotnitzky-Zhao (1994) Efficient Influence Function (EIF) SE with cross-fitting
        # - DML: Chernozhukov et al. (2018) Neyman-orthogonal HC1 score SE
        # - IV-2SLS: HC1 heteroskedasticity-robust structural-residual 2SLS SE
        if analytic_se is not None:
            se = float(analytic_se)
        else:
            # Non-parametric bootstrap SE for IPW / meta-learners
            rng = np.random.default_rng(self.random_seed)
            boot_ates: list[float] = []
            n = len(Y)
            for _ in range(self.bootstrap_rounds):
                idx = rng.integers(0, n, size=n)
                if len(np.unique(T[idx])) < 2:
                    continue
                b_ate, _, _, _ = self._dispatch_estimator(
                    est_method, X[idx], T[idx], Y[idx], Z[idx] if Z is not None else None
                )
                if np.isfinite(b_ate):
                    boot_ates.append(b_ate)
            se = float(np.std(boot_ates, ddof=1)) if len(boot_ates) >= 2 else 0.0

        z_crit = float(norm.ppf(0.975))
        ci_low = float(ate - z_crit * se)
        ci_high = float(ate + z_crit * se)
        if se > 1e-12:
            p_val = float(2.0 * norm.sf(abs(ate) / se))
        else:
            p_val = 1.0 if abs(ate) <= 1e-12 else 0.0

        cate_summary: dict[str, float] = {}
        if cate is not None and len(cate) > 0:
            cate_summary = {
                "mean": round(float(np.mean(cate)), 6),
                "std": round(float(np.std(cate)), 6),
                "min": round(float(np.min(cate)), 6),
                "p25": round(float(np.quantile(cate, 0.25)), 6),
                "median": round(float(np.median(cate)), 6),
                "p75": round(float(np.quantile(cate, 0.75)), 6),
                "max": round(float(np.max(cate)), 6),
            }

        dof_sens = max(len(Y) - X.shape[1] - 2, 1)
        sens_bounds = self.compute_sensitivity_bounds(ate, se, dof=dof_sens)
        extra = {
            **extra,
            "adjustment_columns": dedup_confounders,
            "identification_assumptions": (
                [
                    "Instrument relevance conditional on the specified adjustment columns.",
                    "Instrument exogeneity and an exclusion restriction.",
                    "A correctly specified linear structural effect for the per-unit coefficient.",
                ] if est_method == "iv_2sls" else [
                    "Consistent treatment and outcome definitions, with no interference.",
                    "Exchangeability given the specified pre-treatment adjustment columns.",
                    "Overlap of treatment values over the target population.",
                    *(["A partially linear structural outcome for the per-unit coefficient."] if est_method == "dml" else []),
                ]
            ),
            "sample_accounting": {
                "n_input": len(df),
                "n_complete": len(work),
                "n_excluded_missing": len(df) - len(work),
                "n_treatment_other_than_0_or_1": len(work) - n_control - n_treated,
            },
            "treatment_contract": {
                "kind": "binary_0_1" if binary_method else "numeric",
                "effect_scale": "treated_vs_control" if binary_method else "per_unit_treatment",
                "complete_case_range": [float(np.min(T)), float(np.max(T))],
                "arm_count_definition": "exact_treatment_codes_0_and_1",
                "estimated_propensity_overlap": treatment_overlap,
            },
            "sensitivity_rv_q": sens_bounds["robustness_value_q"],
            "sensitivity_rv_q_alpha": sens_bounds["robustness_value_q_alpha"],
        }

        refutations: dict[str, Any] = {}
        if run_refutations:
            refutations = self._run_refutations(est_method, X, T, Y, Z, ate, se)
            refutations["unobserved_confounder_sensitivity"] = sens_bounds

        logger.info("causal_ate_estimated", method=est_method, ate=round(ate, 4), p_value=round(p_val, 6))
        return CausalEffectResult(
            method=est_method,
            ate=round(float(ate), 6),
            std_error=round(se, 6),
            ci_lower=round(ci_low, 6),
            ci_upper=round(ci_high, 6),
            p_value=round(p_val, 6),
            n_treated=n_treated,
            n_control=n_control,
            cate_summary=cate_summary,
            refutations=refutations,
            details=extra,
        )

    @staticmethod
    def _finite_numeric(values: pd.Series, role: str) -> np.ndarray:
        numeric = pd.to_numeric(values, errors="coerce")
        result = np.asarray(numeric, dtype=float) if not pd.api.types.is_complex_dtype(numeric.dtype) else None
        if result is None or not np.isfinite(result).all():
            raise CausalInferenceError(
                f"{role} values must be finite real numbers.",
                suggestions=[f"Validate the {role.lower()} column before estimation."],
            )
        return result

    def _binary_overlap(self, X: np.ndarray, T: np.ndarray) -> dict[str, Any]:
        # Diagnose common support before propensity clipping can hide separation.
        # This finite-sample diagnostic cannot establish population positivity.
        if X.shape[1] == 0:
            return {"status": "no_confounders", "n_outside_common_support": 0}
        raw, _ = self._fit_propensity_with_raw(X, T)
        control, treated = raw[T == 0], raw[T == 1]
        control_range = [float(control.min()), float(control.max())]
        treated_range = [float(treated.min()), float(treated.max())]
        lower = max(control_range[0], treated_range[0])
        upper = min(control_range[1], treated_range[1])
        if lower > upper:
            raise CausalInferenceError(
                "Estimated propensity ranges do not overlap between treated and control observations.",
                suggestions=["Check the treatment assignment and choose a cohort with comparable treated and control rows."],
            )
        outside = int(np.sum((raw < lower) | (raw > upper)))
        return {
            "status": "partial" if outside else "observed_range",
            "diagnostic": "unclipped_in_sample_logistic_propensity_ranges",
            "control_range": control_range,
            "treated_range": treated_range,
            "common_support_range": [lower, upper],
            "n_outside_common_support": outside,
        }

    def difference_in_differences(
        self,
        df: pd.DataFrame,
        *,
        group_col: str,
        post_col: str,
        outcome_col: str,
        cluster_col: str | None = None,
    ) -> dict[str, Any]:
        """Estimate a 2×2 DiD contrast with independent rows or clusters nested in treatment arms."""
        if cluster_col is not None:
            return self._clustered_did(df, group_col, post_col, outcome_col, cluster_col)
        for c in (group_col, post_col, outcome_col):
            if c not in df.columns:
                raise CausalInferenceError(f"Column '{c}' missing for DiD estimation.")
        for column in (group_col, post_col):
            if not df[column].isin([0, 1]).all():
                raise CausalInferenceError("DiD group and period indicators must contain only zero and one.")
        y11 = df.loc[(df[group_col] == 1) & (df[post_col] == 1), outcome_col].dropna().to_numpy(dtype=float)
        y10 = df.loc[(df[group_col] == 1) & (df[post_col] == 0), outcome_col].dropna().to_numpy(dtype=float)
        y01 = df.loc[(df[group_col] == 0) & (df[post_col] == 1), outcome_col].dropna().to_numpy(dtype=float)
        y00 = df.loc[(df[group_col] == 0) & (df[post_col] == 0), outcome_col].dropna().to_numpy(dtype=float)
        if min(len(y11), len(y10), len(y01), len(y00)) < 1:
            raise CausalInferenceError("All four 2x2 group x post cells must contain at least one observation.")

        # Singleton cells (1 observation per cell) have zero degrees of freedom
        _any_singleton = min(len(y11), len(y10), len(y01), len(y00)) < 2
        g1_post, g1_pre = float(np.mean(y11)), float(np.mean(y10))
        g0_post, g0_pre = float(np.mean(y01)), float(np.mean(y00))
        did = (g1_post - g1_pre) - (g0_post - g0_pre)
        def _var_cell(arr: np.ndarray) -> float:
            return float(np.var(arr, ddof=1) / len(arr)) if len(arr) > 1 else 0.0

        if _any_singleton:
            # Zero degrees of freedom: SE, CI, and p-value are undefined
            return {
                "did_estimate": round(did, 6),
                "std_error": float("nan"),
                "ci_lower": float("nan"),
                "ci_upper": float("nan"),
                "p_value": float("nan"),
                "treated_change": round(g1_post - g1_pre, 6),
                "control_change": round(g0_post - g0_pre, 6),
                "treated_pre": round(g1_pre, 6),
                "treated_post": round(g1_post, 6),
                "control_pre": round(g0_pre, 6),
                "control_post": round(g0_post, 6),
            }

        se = float(np.sqrt(_var_cell(y11) + _var_cell(y10) + _var_cell(y01) + _var_cell(y00)))
        z_crit = float(norm.ppf(0.975))
        p_val = float(2.0 * norm.sf(abs(did) / se)) if se > 1e-12 else (1.0 if abs(did) <= 1e-12 else 0.0)
        return {
            "did_estimate": round(did, 6),
            "std_error": round(se, 6),
            "ci_lower": round(did - z_crit * se, 6),
            "ci_upper": round(did + z_crit * se, 6),
            "p_value": round(p_val, 6),
            "treated_change": round(g1_post - g1_pre, 6),
            "control_change": round(g0_post - g0_pre, 6),
            "treated_pre": round(g1_pre, 6),
            "treated_post": round(g1_post, 6),
            "control_pre": round(g0_pre, 6),
            "control_post": round(g0_post, 6),
        }

    @staticmethod
    def _clustered_did(
        df: pd.DataFrame, group_col: str, post_col: str, outcome_col: str, cluster_col: str,
    ) -> dict[str, Any]:
        columns = [group_col, post_col, outcome_col, cluster_col]
        if len(set(columns)) != len(columns) or any(col not in df for col in columns):
            raise CausalInferenceError("Clustered DiD requires four distinct columns.")
        work = df[columns].dropna(subset=[outcome_col])
        if (
            work[cluster_col].isna().any() or work[group_col].isna().any() or work[post_col].isna().any()
            or not df[group_col].dropna().isin([0, 1]).all() or not df[post_col].dropna().isin([0, 1]).all()
        ):
            raise CausalInferenceError("Clustered DiD requires complete cluster IDs and binary treatment and period values.")
        outcomes = pd.to_numeric(work[outcome_col], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(outcomes).all():
            raise CausalInferenceError("Clustered DiD outcomes must be finite numeric values.")
        cluster_codes, clusters = pd.factorize(work[cluster_col], sort=False)
        group = work[group_col].to_numpy(dtype=int)
        post = work[post_col].to_numpy(dtype=int)
        if len(np.unique(np.column_stack((cluster_codes, group)), axis=0)) != len(clusters):
            raise CausalInferenceError("Each independent cluster must belong to one treatment arm.")
        cells = 2 * group + post
        counts = np.bincount(cells, minlength=4)
        if np.any(counts == 0):
            raise CausalInferenceError("All four 2×2 cells require observed outcomes.")
        means = np.bincount(cells, weights=outcomes) / counts
        contrast = np.array([1, -1, -1, 1])
        scores = contrast[cells] * (outcomes - means[cells]) / counts[cells]
        effects = np.bincount(cluster_codes, weights=scores, minlength=len(clusters))
        arm_clusters = [int(np.unique(cluster_codes[group == arm]).size) for arm in (0, 1)]
        degrees = min(arm_clusters) - 1
        estimate = float(contrast @ means)
        report: dict[str, Any] = {
            "did_estimate": estimate, "std_error": None, "ci_lower": None, "ci_upper": None, "p_value": None,
            "control_pre": float(means[0]), "control_post": float(means[1]),
            "treated_pre": float(means[2]), "treated_post": float(means[3]),
            "control_change": float(means[1] - means[0]), "treated_change": float(means[3] - means[2]),
            "inference_method": "cluster_sandwich_conservative_t",
            "cluster_correction": "CR1",
            "std_error_cr1s": None,
            "control_clusters": arm_clusters[0], "treated_clusters": arm_clusters[1], "degrees_of_freedom": degrees,
            "inference_status": "insufficient_clusters" if degrees < 1 else "degenerate_cluster_variance",
            "sample_accounting": {
                "n_input": len(df), "n_complete": len(work), "n_excluded_missing": len(df) - len(work),
                "cell_counts": dict(zip(("control_pre", "control_post", "treated_pre", "treated_post"), counts.tolist(), strict=True)),
            },
            "identification_assumptions": [
                "Parallel untreated trends and no anticipation or interference.",
                "Comparable pre-period and post-period observations within each treatment arm.",
                "Independent clusters with constant treatment group membership.",
            ],
        }
        if degrees >= 1 and float(effects @ effects) > 0:
            se = float(np.sqrt(len(clusters) / (len(clusters) - 1) * (effects @ effects)))
            # CR1S additionally corrects for the four fitted cell means.
            if len(work) > 4:
                report["std_error_cr1s"] = se * float(np.sqrt((len(work) - 1) / (len(work) - 4)))
            half_width = float(student_t.ppf(0.975, degrees)) * se
            report.update(
                std_error=se, ci_lower=estimate - half_width, ci_upper=estimate + half_width,
                p_value=float(2 * student_t.sf(abs(estimate) / se, degrees)), inference_status="estimated",
            )
        return report

    def _dispatch_estimator(
        self,
        method: str,
        X: np.ndarray,
        T: np.ndarray,
        Y: np.ndarray,
        Z: np.ndarray | None,
    ) -> tuple[float, np.ndarray | None, dict[str, Any], float | None]:
        if X.shape[1] == 0 and method != "iv_2sls":
            X = np.zeros((len(Y), 1), dtype=float)
        if method == "ipw":
            ps_raw, ps = self._fit_propensity_with_raw(X, T)
            w1 = T / ps
            w0 = (1.0 - T) / (1.0 - ps)
            sum_w1 = max(float(np.sum(w1)), 1e-12)
            sum_w0 = max(float(np.sum(w0)), 1e-12)
            # Hájek (1971) normalized / stabilized IPW: exact shift invariance and markedly lower variance than HT
            mu1_hajek = float(np.sum(w1 * Y) / sum_w1)
            mu0_hajek = float(np.sum(w0 * Y) / sum_w0)
            ate_hajek = mu1_hajek - mu0_hajek
            ate_ht = float(np.mean(w1 * Y - w0 * Y))
            ess1 = float((sum_w1**2) / max(float(np.sum(w1**2)), 1e-12))
            ess0 = float((sum_w0**2) / max(float(np.sum(w0**2)), 1e-12))
            bal = self._compute_covariate_balance_smd(
                X,
                T,
                w_treated=w1[T == 1],
                w_control=w0[T == 0],
            )
            return (
                ate_hajek,
                None,
                {
                    "ipw_variant": "hajek_stabilized",
                    "horvitz_thompson_ate": round(ate_ht, 6),
                    "mean_propensity": round(float(np.mean(ps)), 4),
                    "effective_sample_size_treated": round(ess1, 2),
                    "effective_sample_size_control": round(ess0, 2),
                    "propensity_trimmed_share": round(float(np.mean(ps_raw != ps)), 4),  # Legacy alias; no rows trimmed.
                    **self._propensity_clip_details(ps_raw, ps),
                    **bal,
                },
                None,
            )

        if method == "psm":
            ps_raw, ps_clipped = self._fit_propensity_with_raw(X, T)
            # Matching uses untrimmed propensity distances. Pool repeated scores
            # once, then split mass equally across all nearest donors.
            ps = ps_raw.ravel()
            n = len(Y)
            t_idx = np.flatnonzero(T == 1)
            c_idx = np.flatnonzero(T == 0)
            if min(len(t_idx), len(c_idx)) < 2:
                raise CausalInferenceError("PSM requires at least 2 treated and 2 control observations.")
            k_m = np.zeros(n)
            weight_squares = np.zeros(n)

            def matched_outcomes(recipients: np.ndarray, donors: np.ndarray) -> np.ndarray:
                levels, inverse, counts = np.unique(ps[donors], return_inverse=True, return_counts=True)
                sums = np.bincount(inverse, weights=Y[donors])
                scores = ps[recipients]
                pos = np.searchsorted(levels, scores)
                left = np.maximum(pos - 1, 0)
                right = np.minimum(pos, len(levels) - 1)
                dl = np.abs(scores - levels[left])
                dr = np.abs(scores - levels[right])
                use_left = dl <= dr
                use_right = (dr <= dl) & (left != right)
                mass = 1.0 / (counts[left] * use_left + counts[right] * use_right)
                for power, target in ((1, k_m), (2, weight_squares)):
                    by_level = np.zeros(len(levels))
                    np.add.at(by_level, left, use_left * mass**power)
                    np.add.at(by_level, right, use_right * mass**power)
                    target[donors] = by_level[inverse]
                return np.asarray((sums[left] * use_left + sums[right] * use_right) * mass)

            tau_treated = Y[t_idx] - matched_outcomes(t_idx, c_idx)
            tau_control = matched_outcomes(c_idx, t_idx) - Y[c_idx]
            att = float(np.mean(tau_treated))
            atc = float(np.mean(tau_control))
            tau_i = np.empty(n)
            tau_i[t_idx] = tau_treated
            tau_i[c_idx] = tau_control
            ate = float(np.mean(tau_i))

            # Include all same-arm ties at the second-neighbour radius. Prefix
            # sums avoid quadratic materialization for large repeated-score groups.
            sigma2_hat = np.zeros(n)
            for arm in (t_idx, c_idx):
                order = arm[np.argsort(ps[arm], kind="stable")]
                scores = ps[order]
                positions = np.arange(len(order))
                distances = np.full((len(order), 4), np.inf)
                for col, offset in enumerate((-2, -1, 1, 2)):
                    neighbor = positions + offset
                    valid = (neighbor >= 0) & (neighbor < len(order))
                    distances[valid, col] = np.abs(scores[valid] - scores[neighbor[valid]])
                radius = np.sort(distances, axis=1)[:, min(2, len(order) - 1) - 1]
                lo = np.searchsorted(scores, np.nextafter(scores - radius, -np.inf))
                hi = np.searchsorted(scores, np.nextafter(scores + radius, np.inf), side="right")
                count = hi - lo - 1
                prefix = np.r_[0.0, np.cumsum(Y[order])]
                other_mean = (prefix[hi] - prefix[lo] - Y[order]) / count
                sigma2_hat[order] = count / (count + 1) * (Y[order] - other_mean)**2

            # Remove donor noise already counted by the empirical contrasts.
            # For single matches weight_squares == k_m, recovering K^2 + K.
            correction = k_m**2 + 2 * k_m - weight_squares
            var_pate = float(np.sum((tau_i - ate)**2 + correction * sigma2_hat) / n**2)
            var_sate = float(np.sum(((1.0 + k_m) ** 2) * sigma2_hat) / (n * n))
            ai_se = float(np.sqrt(max(var_pate, var_sate, 0.0)))
            bal_psm = self._compute_covariate_balance_smd(
                X, T, w_treated=np.ones(len(t_idx)), w_control=k_m[c_idx],
            )
            return (
                ate,
                tau_i,
                {
                    "att": round(att, 6),
                    "atc": round(atc, 6),
                    "se_method": "abadie_imbens_2006_analytical",
                    "estimated_propensity_variance_adjusted": False,
                    "uncertainty_note": (
                        "Does not apply the Abadie–Imbens (2016) estimated-propensity correction. "
                        "The interval was conservative in the audited simulation; nominal coverage is not guaranteed."
                    ),
                    **self._propensity_clip_details(ps_raw, ps_clipped),
                    "variance_rule": "maximum_of_pate_and_conditional_sate_variance",
                    "max_match_multiplicity": float(np.max(k_m)),
                    "matching_rule": "equal_weight_nearest_raw_propensity",
                    "sate_std_error": round(float(np.sqrt(max(var_sate, 0.0))), 6),
                    **bal_psm,
                },
                ai_se,
            )

        if method == "dml":
            # Cross-fitted Robinson partialling-out Double Machine Learning (Chernozhukov et al. 2018)
            n = len(Y)
            kf = KFold(n_splits=min(5, max(2, n // 10)), shuffle=True, random_state=self.random_seed)
            y_res = np.zeros_like(Y)
            t_res = np.zeros_like(T)
            for tr, va in kf.split(X):
                m_y = GradientBoostingRegressor(max_depth=3, n_estimators=60, random_state=self.random_seed).fit(X[tr], Y[tr])
                m_t = GradientBoostingRegressor(max_depth=3, n_estimators=60, random_state=self.random_seed).fit(X[tr], T[tr])
                y_res[va] = Y[va] - m_y.predict(X[va])
                t_res[va] = T[va] - m_t.predict(X[va])
            denom = float(np.dot(t_res, t_res))
            theta = float(np.dot(t_res, y_res) / max(denom, 1e-12))
            # Neyman-orthogonal HC1 variance: Var(theta) = (n/(n-1)) * sum(t_res^2 * eps^2) / (sum(t_res^2))^2
            eps = y_res - theta * t_res
            dof_scale = float(n) / max(float(n - 1), 1.0)
            dml_se = float(np.sqrt(dof_scale * float(np.sum((t_res * eps) ** 2))) / max(denom, 1e-12))
            return (
                theta,
                None,
                {
                    "orthogonal_score_r2": round(float(1.0 - np.var(eps) / max(np.var(y_res), 1e-12)), 4),
                    "cross_fit_folds": kf.n_splits,
                    "nuisance_fit_scope": "cross_fitted_complete_cases",
                    "se_method": "neyman_orthogonal_hc1",
                },
                dml_se,
            )

        if method == "iv_2sls":
            if Z is None:
                raise CausalInferenceError("Method 'iv_2sls' requires 'instrument_col'.")
            return self._estimate_iv_2sls(X, T, Y, Z)

        if method == "s_learner":
            reg = RandomForestRegressor(n_estimators=80, max_depth=6, random_state=self.random_seed)
            reg.fit(np.column_stack([X, T]), Y)
            y1 = reg.predict(np.column_stack([X, np.ones(len(X))]))
            y0 = reg.predict(np.column_stack([X, np.zeros(len(X))]))
            cate = y1 - y0
            return float(np.mean(cate)), cate, {}, None

        if method == "t_learner":
            m1 = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X[T == 1], Y[T == 1])
            m0 = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X[T == 0], Y[T == 0])
            cate = m1.predict(X) - m0.predict(X)
            return float(np.mean(cate)), cate, {}, None

        if method == "x_learner":
            ps_raw, ps = self._fit_propensity_with_raw(X, T)
            m1 = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X[T == 1], Y[T == 1])
            m0 = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X[T == 0], Y[T == 0])
            d1 = Y[T == 1] - m0.predict(X[T == 1])
            d0 = m1.predict(X[T == 0]) - Y[T == 0]
            tau1 = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X[T == 1], d1).predict(X)
            tau0 = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X[T == 0], d0).predict(X)
            cate = ps * tau0 + (1.0 - ps) * tau1
            return float(np.mean(cate)), cate, self._propensity_clip_details(ps_raw, ps), None

        # Default: Cross-fitted Doubly Robust Augmented IPW (AIPW; Robins, Rotnitzky & Zhao 1994)
        n = len(Y)
        t_int = T.astype(int)
        min_arm = int(min(np.sum(t_int == 1), np.sum(t_int == 0)))
        n_splits = min(5, max(2, min_arm // 3))
        ps_raw_oof = np.empty(n, dtype=float)
        ps_oof = np.empty(n, dtype=float)
        m1_oof = np.empty(n, dtype=float)
        m0_oof = np.empty(n, dtype=float)

        if n_splits >= 2 and min_arm >= 4:
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_seed)
            for tr, va in skf.split(X, t_int):
                ps_raw_oof[va], ps_oof[va] = self._fit_propensity_with_raw(X[tr], T[tr], X_eval=X[va])
                r1 = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X[tr][T[tr] == 1], Y[tr][T[tr] == 1])
                r0 = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X[tr][T[tr] == 0], Y[tr][T[tr] == 0])
                m1_oof[va] = r1.predict(X[va])
                m0_oof[va] = r0.predict(X[va])
        else:
            ps_raw_oof, ps_oof = self._fit_propensity_with_raw(X, T)
            m1_oof = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X[T == 1], Y[T == 1]).predict(X)
            m0_oof = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X[T == 0], Y[T == 0]).predict(X)

        psi = (m1_oof - m0_oof) + T * (Y - m1_oof) / ps_oof - (1.0 - T) * (Y - m0_oof) / (1.0 - ps_oof)
        ate = float(np.mean(psi))
        # Efficient Influence Function (EIF) SE: sd(psi, ddof=1) / sqrt(n)
        eif_se = float(np.sqrt(np.var(psi, ddof=1) / n)) if n > 1 else 0.0
        bal_aipw = self._compute_covariate_balance_smd(
            X,
            T,
            w_treated=(1.0 / ps_oof[T == 1]),
            w_control=(1.0 / (1.0 - ps_oof[T == 0])),
        )
        return (
            ate,
            (m1_oof - m0_oof),
            {
                "mean_propensity": round(float(np.mean(ps_oof)), 4),
                **self._propensity_clip_details(ps_raw_oof, ps_oof),
                "cross_fit_folds": n_splits if min_arm >= 4 else 1,
                "nuisance_fit_scope": "cross_fitted_complete_cases" if min_arm >= 4 else "in_sample_complete_cases",
                "se_method": "efficient_influence_function",
                "variance_rule": "sample_variance_of_influence_scores_divided_by_n",
                **bal_aipw,
            },
            eif_se,
        )

    @staticmethod
    def _estimate_iv_2sls(
        X: np.ndarray, T: np.ndarray, Y: np.ndarray, Z: np.ndarray,
    ) -> tuple[float, None, dict[str, Any], float]:
        """Solve the just-identified 2SLS equation after projecting out the intercept and controls."""
        n = len(T)
        # Standardize the design before checking its rank so changing units does
        # not turn a redundant instrument into a numerically independent one.
        controls = np.column_stack((np.ones(n), X))
        scales = np.max(np.abs(controls), axis=0)
        controls = controls / np.where(scales > 0, scales, 1.0)
        controls[:, 1:] -= controls[:, 1:].mean(axis=0)
        norms = np.linalg.norm(controls, axis=0)
        controls /= np.where(norms > 0, norms, 1.0)
        u, singular_values, _ = np.linalg.svd(controls, full_matrices=False)
        tolerance = np.finfo(float).eps * max(controls.shape)
        basis = u[:, singular_values > tolerance * singular_values[0]]
        residual_dof = n - basis.shape[1] - 1
        if residual_dof < 1:
            raise CausalInferenceError(
                "IV-2SLS requires positive residual degrees of freedom after adjustment.",
                suggestions=["Use fewer adjustment columns or provide more complete observations."],
            )

        def residualize(vector: np.ndarray) -> np.ndarray:
            return np.asarray(vector - basis @ (basis.T @ vector), dtype=float)

        instrument_scale = float(np.max(np.abs(Z)))
        z = Z / instrument_scale if instrument_scale else Z
        z = z - z.mean()
        z_residual = residualize(z)
        z_norm = float(np.linalg.norm(z_residual))
        if z_norm <= tolerance * np.linalg.norm(z):
            raise CausalInferenceError(
                "IV-2SLS is unidentified: the instrument has no independent variation after adjustment.",
                suggestions=["Choose an instrument that varies independently of the specified adjustment columns."],
            )
        z_unit = z_residual / z_norm

        treatment_scale = float(np.max(np.abs(T))) or 1.0
        t = T / treatment_scale
        t = t - t.mean()
        t_residual = residualize(t)
        t_norm = float(np.linalg.norm(t_residual))
        first_stage = float(z_unit @ t_residual)
        if t_norm <= tolerance * np.linalg.norm(t) or abs(first_stage) <= tolerance * t_norm:
            raise CausalInferenceError(
                "IV-2SLS is unidentified: the instrument does not explain treatment variation after adjustment.",
                suggestions=["Choose an instrument with a measurable conditional association with treatment."],
            )

        first_stage_error = float(np.linalg.norm(t_residual - first_stage * z_unit))
        perfect_first_stage = first_stage_error <= tolerance * t_norm
        partial_r2 = min((first_stage / t_norm) ** 2, 1.0)
        partial_f = None if perfect_first_stage else (first_stage / first_stage_error) ** 2 * residual_dof

        outcome_scale = float(np.max(np.abs(Y))) or 1.0
        y = Y / outcome_scale
        y_residual = residualize(y - y.mean())
        standardized_effect = float(z_unit @ y_residual) / first_stage
        # The HC1 sandwich uses structural residuals with actual treatment.
        structural_residuals = y_residual - standardized_effect * t_residual
        standardized_se = float(np.sqrt(n / residual_dof) * np.linalg.norm(z_unit * structural_residuals)) / abs(first_stage)
        scale_ratio = outcome_scale / treatment_scale
        se = standardized_se * scale_ratio
        effect = standardized_effect * scale_ratio
        if not np.isfinite([effect, se]).all():
            raise CausalInferenceError(
                "IV-2SLS produced a non-finite effect or standard error.",
                suggestions=["Check the numerical scale and conditional relevance of the instrument."],
            )

        # Stock–Yogo (2005) benchmark for one excluded instrument and one endogenous regressor.
        return effect, None, {
            "first_stage_partial_f": round(partial_f, 4) if partial_f is not None else None,
            "first_stage_partial_r2": round(partial_r2, 4),
            "first_stage_r2_instrument": round(partial_r2, 4),
            "first_stage_fit": "perfect" if perfect_first_stage else "estimated",
            "stock_yogo_10pct_cv": 16.38,
            "weak_instrument_warning": partial_f is not None and partial_f < 16.38,
            "se_method": "2sls_structural_hc1",
        }, se

    def _fit_propensity_with_raw(
        self, X: np.ndarray, T: np.ndarray, X_eval: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1.0, max_iter=500, random_state=self.random_seed),
        )
        clf.fit(X, T.astype(int))
        target_X = X if X_eval is None else X_eval
        raw = np.asarray(clf.predict_proba(target_X)[:, 1], dtype=float)
        return raw, np.clip(raw, *_PROPENSITY_CLIP_BOUNDS)

    @staticmethod
    def _propensity_clip_details(raw: np.ndarray, clipped: np.ndarray) -> dict[str, Any]:
        return {
            "propensity_clip_bounds": list(_PROPENSITY_CLIP_BOUNDS),
            "propensity_clipped_share": float(np.mean(raw != clipped)),
        }

    def _run_refutations(
        self,
        method: str,
        X: np.ndarray,
        T: np.ndarray,
        Y: np.ndarray,
        Z: np.ndarray | None,
        original_ate: float,
        original_se: float,
    ) -> dict[str, Any]:
        rng = np.random.default_rng(self.random_seed + 101)
        def estimate(
            controls: np.ndarray, treatment: np.ndarray, outcome: np.ndarray, instrument: np.ndarray | None,
        ) -> float | dict[str, Any]:
            try:
                effect, _, _, _ = self._dispatch_estimator(method, controls, treatment, outcome, instrument)
            except CausalInferenceError as exc:
                if method != "iv_2sls":
                    raise
                return {"status": "unavailable", "reason": exc.message}
            return effect

        # Treatment permutation destroys the identifying first stage of IV-2SLS.
        T_placebo = rng.permutation(T)
        placebo_ate = (
            {"status": "unavailable", "reason": "Permuting treatment breaks the instrument–treatment relationship."}
            if method == "iv_2sls" else estimate(X, T_placebo, Y, Z)
        )

        # 2. Random common cause (adding noise confounder should not materially shift ATE)
        X_aug = np.column_stack([X, rng.normal(0.0, 1.0, size=len(X))])
        rcc_ate = estimate(X_aug, T, Y, Z)

        # 3. 80% data subset stability check (preserve >=2 per arm for binary-treatment estimators)
        sub_size = max(4, int(len(Y) * 0.8))
        sub_idx = rng.choice(len(Y), size=sub_size, replace=False)
        if method not in {"dml", "iv_2sls"}:
            for _ in range(10):
                if int(np.sum(T[sub_idx] == 1)) >= 2 and int(np.sum(T[sub_idx] == 0)) >= 2:
                    break
                sub_idx = rng.choice(len(Y), size=sub_size, replace=False)
        sub_ate = estimate(X[sub_idx], T[sub_idx], Y[sub_idx], Z[sub_idx] if Z is not None else None)

        # Sensitivity diagnostics, not hypothesis tests. Both the relative
        # term and the uncertainty floor scale with the outcome's units.
        se_available = np.isfinite(original_se) and original_se > 0.0
        scale = original_se if se_available else float(np.std(Y, ddof=1) / np.sqrt(len(Y)))
        scale_basis = "ate_standard_error" if se_available else "outcome_sd_over_sqrt_n"

        def assess(estimate: float | dict[str, Any], reference: float, relative: float, se_multiplier: float) -> dict[str, Any]:
            if isinstance(estimate, dict):
                return estimate
            tolerance = max(abs(original_ate) * relative, se_multiplier * scale)
            return {
                "estimated_ate": round(float(estimate), 6),
                "delta": round(abs(estimate - reference), 6),
                "tolerance": tolerance,
                "tolerance_scale_basis": scale_basis,
                "passed": abs(estimate - reference) <= tolerance,
            }

        return {
            "placebo_treatment": assess(placebo_ate, 0.0, 0.35, 2.0),
            "random_common_cause": assess(rcc_ate, original_ate, 0.15, 1.0),
            "data_subset_80pct": assess(sub_ate, original_ate, 0.25, 2.0),
        }

    @staticmethod
    def _compute_covariate_balance_smd(
        X: np.ndarray,
        T: np.ndarray,
        *,
        w_treated: np.ndarray | None = None,
        w_control: np.ndarray | None = None,
        matched_treated_X: np.ndarray | None = None,
        matched_control_X: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Compute Austin (2009, Stat. Med. 28:3083-3107) unadjusted and adjusted Standardized Mean Differences (SMD)."""
        X1 = X[T == 1]
        X0 = X[T == 0]
        if X.shape[1] == 0 or len(X1) < 2 or len(X0) < 2:
            return {
                "max_abs_smd_unadjusted": 0.0,
                "max_abs_smd_adjusted": 0.0,
                "covariate_balance_achieved": True,
            }
        v1 = np.var(X1, axis=0, ddof=1)
        v0 = np.var(X0, axis=0, ddof=1)
        pooled_sd = np.sqrt(0.5 * (v1 + v0))
        valid = pooled_sd > 1e-12
        if not np.any(valid):
            return {
                "max_abs_smd_unadjusted": 0.0,
                "max_abs_smd_adjusted": 0.0,
                "covariate_balance_achieved": True,
            }
        denom = np.where(valid, pooled_sd, 1.0)
        smd_raw = np.where(valid, np.abs(np.mean(X1, axis=0) - np.mean(X0, axis=0)) / denom, 0.0)

        if matched_treated_X is not None and matched_control_X is not None:
            m1_adj = np.mean(matched_treated_X, axis=0)
            m0_adj = np.mean(matched_control_X, axis=0)
        elif w_treated is not None and w_control is not None and float(np.sum(w_treated)) > 0 and float(np.sum(w_control)) > 0:
            m1_adj = np.average(X1, axis=0, weights=w_treated)
            m0_adj = np.average(X0, axis=0, weights=w_control)
        else:
            m1_adj = np.mean(X1, axis=0)
            m0_adj = np.mean(X0, axis=0)

        smd_adj = np.where(valid, np.abs(m1_adj - m0_adj) / denom, 0.0)
        max_raw = float(np.max(smd_raw))
        max_adj = float(np.max(smd_adj))
        return {
            "max_abs_smd_unadjusted": round(max_raw, 4),
            "max_abs_smd_adjusted": round(max_adj, 4),
            "covariate_balance_achieved": bool(max_adj < 0.10),
        }

    @staticmethod
    def compute_sensitivity_bounds(
        ate: float,
        std_error: float,
        dof: int,
        *,
        q: float = 1.0,
        alpha: float = 0.05,
    ) -> dict[str, Any]:
        """Cinelli & Hazlett (2020, JRSS-B 82(1):39-67, Eq. 17-19) Omitted Variable Bias Robustness Values.

        Computes ``partial_r2_treatment_outcome`` (``R^2_{Y~T|X}``), ``robustness_value_q`` (``RV_q``: minimum
        partial R^2 an unobserved confounder must share with BOTH treatment and outcome to reduce the point
        estimate by fraction ``q``), and ``robustness_value_q_alpha`` (``RV_{q,alpha}``: minimum partial R^2
        required to render the effect statistically insignificant at level ``alpha``).
        """
        df_eff = max(int(dof), 1)
        q_eff = float(np.clip(q, 1e-6, 1.0))
        if std_error <= 1e-12 or abs(ate) <= 1e-12:
            return {
                "method": "cinelli_hazlett_2020_ovb",
                "t_statistic": 0.0,
                "dof": df_eff,
                "partial_r2_treatment_outcome": 0.0,
                "robustness_value_q": 0.0,
                "robustness_value_q_alpha": 0.0,
                "alpha": float(alpha),
                "robust_to_moderate_confounding": False,
            }
        t_stat = abs(float(ate)) / float(std_error)
        r2_yd = float((t_stat * t_stat) / (t_stat * t_stat + df_eff))
        f_y = float(t_stat / np.sqrt(df_eff))
        f_q = q_eff * f_y
        rv_q = float(0.5 * (np.sqrt(f_q**4 + 4.0 * (f_q**2)) - (f_q**2)))

        adjusted_df = df_eff - 1
        t_crit = float(student_t.ppf(1.0 - alpha / 2.0, df=adjusted_df)) if adjusted_df else float("inf")
        f_qa = max(f_q - (t_crit / float(np.sqrt(max(adjusted_df, 1)))), 0.0)
        rv_qa = float(0.5 * (np.sqrt(f_qa**4 + 4.0 * (f_qa**2)) - (f_qa**2))) if f_qa > 0.0 else 0.0
        return {
            "method": "cinelli_hazlett_2020_ovb",
            "t_statistic": round(t_stat, 6),
            "dof": df_eff,
            "partial_r2_treatment_outcome": round(r2_yd, 6),
            "robustness_value_q": round(rv_q, 6),
            "robustness_value_q_alpha": round(rv_qa, 6),
            "alpha": float(alpha),
            "robust_to_moderate_confounding": bool(rv_qa >= 0.05),
        }

    @staticmethod
    def export_dowhy_gml(treatment_col: str, outcome_col: str, confounders: list[str]) -> str:
        """Export a DoWhy-compatible GML causal DAG string for external graph/refutation tooling."""

        def _esc(val: str) -> str:
            return str(val).replace("\\", "\\\\").replace('"', '\\"')

        t_esc = _esc(treatment_col)
        y_esc = _esc(outcome_col)
        c_esc = [_esc(c) for c in dict.fromkeys(confounders) if c not in {treatment_col, outcome_col}]
        nodes = [t_esc, y_esc, *c_esc]
        lines = ["graph [", "  directed 1"]
        for n in nodes:
            lines.append(f'  node [ id "{n}" label "{n}" ]')
        lines.append(f'  edge [ source "{t_esc}" target "{y_esc}" ]')
        for c in c_esc:
            lines.append(f'  edge [ source "{c}" target "{t_esc}" ]')
            lines.append(f'  edge [ source "{c}" target "{y_esc}" ]')
        lines.append("]")
        return "\n".join(lines)

