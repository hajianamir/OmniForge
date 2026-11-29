"""Independent regression contracts for the audit of main at 1a2a0be."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from scipy import stats

import omniforge
from omniforge.causal.inference import CausalInferenceEngine
from omniforge.core.exceptions import DataValidationError, FeatureEngineeringError
from omniforge.eda.statistics import StatisticalAnalyzer
from omniforge.evaluation.equations import ModelEquationExtractor
from omniforge.evaluation.fairness import FairnessReport
from omniforge.features.inference import WorkbenchInputPreprocessor
from omniforge.mlops.drift import DriftDetector
from omniforge.models.baselines import LogisticBaseline


@pytest.mark.parametrize("sa,sb,ties", [(447, 447, False), (447, 449, False), (503, 407, True)])
def test_moses_limits_and_hl_are_full_sample_ranks(sa: int, sb: int, ties: bool) -> None:
    rng = np.random.default_rng(504)
    a, b = rng.normal(0.4, 1, sa), rng.normal(size=sb)
    if ties:
        a, b = np.around(a, 1), np.around(b, 1)
    diffs = np.sort((a[:, None] - b).ravel())
    k = max(0, int(np.floor(len(diffs) / 2 - stats.norm.isf(0.025) * np.sqrt(len(diffs) * (sa + sb + 1) / 12))))
    res = StatisticalAnalyzer.two_sample_test(a, b, parametric=False)
    assert res.ci_low == round(float(diffs[k]), 4)
    assert res.ci_high == round(float(diffs[-k - 1]), 4)
    assert res.details["hodges_lehmann_shift"] == round(float(np.median(diffs)), 6)
    assert res.details["effect_size_scan"]["n_scanned_a"] == sa
    assert res.details["effect_size_scan"]["n_scanned_b"] == sb
    assert res.details["ci_method"] == "moses_full_sample_normal_rank"
    assert res.p_value == stats.mannwhitneyu(a, b).pvalue


def test_moses_implicit_selection_handles_multiple_float_scales_and_ties() -> None:
    from omniforge.eda.statistics import _pairwise_difference_quantiles

    rng = np.random.default_rng(707)
    values = np.array([-1e300, -1e100, -1.0, -1e-200, -0.0, 0.0, 1e-200, 1.0, 1e100, 1e300])
    a = rng.choice(values, 510)
    b = rng.choice(values, 405)
    diffs = np.sort((a[:, None] - b).ravel())
    ranks = [0, len(diffs) - 1, *rng.integers(0, len(diffs), size=25).tolist(), len(diffs) // 2]
    assert np.array_equal(_pairwise_difference_quantiles(a, b, ranks), diffs[ranks])


@pytest.mark.parametrize("kind,max_delay,min_detected", [("normal", 60, 12), ("binary", 110, 10)])
def test_variance_adwin_shift_detection(kind: str, max_delay: int, min_detected: int) -> None:
    rng = np.random.default_rng(4242)
    delays = []
    for _ in range(12):
        stream = (np.r_[rng.normal(0, 1, 300), rng.normal(2, 1, 200)] if kind == "normal"
                  else np.r_[rng.binomial(1, 0.2, 300), rng.binomial(1, 0.5, 200)])
        alarms = DriftDetector.detect_concept_drift_adwin(stream)["drift_indices"]
        assert all(idx >= 300 for idx in alarms)
        if alarms:
            delays.append(alarms[0] - 300)
    assert len(delays) >= min_detected
    assert np.median(delays) < max_delay


def test_adwin_smallsample_and_affine_invariance() -> None:
    detect = DriftDetector.detect_concept_drift_adwin
    data = np.r_[np.zeros(60), np.ones(60)]
    reference = detect(data)
    assert reference["drift_detected"] is True
    assert detect(1e-200 * data)["drift_indices"] == reference["drift_indices"]
    assert detect(-5 * data + 50)["drift_indices"] == reference["drift_indices"]
    assert detect(np.r_[np.nan, np.ones(100), np.inf])["drift_detected"] is False
    assert detect(np.ones(19))["final_window_size"] == 19
    with pytest.raises(DataValidationError, match="delta"):
        detect(data, delta=0.0)


def _study(n: int = 180) -> pd.DataFrame:
    rng = np.random.default_rng(521)
    x = rng.normal(size=n)
    tr = rng.binomial(1, 1 / (1 + np.exp(-x)))
    return pd.DataFrame({"x": x, "t": tr, "y": 2 * tr + x + rng.normal(size=n)})


@pytest.mark.parametrize("method", ["aipw", "ipw", "psm", "x_learner"])
def test_propensity_clipping_reports_actual_affected_predictions(method: str, monkeypatch: pytest.MonkeyPatch) -> None:
    df = _study()
    observed: list[int] = []
    engine = CausalInferenceEngine(bootstrap_rounds=10)

    def fit(_X: np.ndarray, _T: np.ndarray, X_eval: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        x = (_X if X_eval is None else X_eval)[:, 0]
        if X_eval is not None:
            observed.append(len(x))
        raw = np.where(x > 0.4, 0.99, np.where(x < -0.6, 0.01, 0.55))
        return raw, np.clip(raw, 0.05, 0.95)

    monkeypatch.setattr(engine, "_fit_propensity_with_raw", fit)
    res = engine.estimate_ate(df, treatment_col="t", outcome_col="y", confounders=["x"], method=method,
                              run_refutations=False)
    expected = np.mean((df.x > 0.4) | (df.x < -0.6))
    assert res.details["propensity_clip_bounds"] == [0.05, 0.95]
    assert res.details["propensity_clipped_share"] == expected
    if method == "aipw":
        assert sum(observed) == len(df) and len(observed) == res.details["cross_fit_folds"]
    if method == "ipw":
        assert res.details["propensity_trimmed_share"] == round(float(expected), 4)
    if method == "psm":
        assert res.details["estimated_propensity_variance_adjusted"] is False
        assert "nominal coverage is not guaranteed" in res.details["uncertainty_note"]
        assert res.std_error > 0


def test_refutation_flags_and_tolerances_follow_outcome_units() -> None:
    df = _study()
    engine = CausalInferenceEngine(bootstrap_rounds=10)
    methods = ("placebo_treatment", "random_common_cause", "data_subset_80pct")
    refutations = []
    for factor in (1.0, 0.001, 1_000.0):
        res = engine.estimate_ate(df.assign(y=df.y * factor), treatment_col="t", outcome_col="y",
                                  confounders=["x"], method="aipw")
        refutations.append(res.refutations)
    for name in methods:
        ref, tiny, large = (r[name] for r in refutations)
        assert tiny["tolerance_scale_basis"] == "ate_standard_error"
        assert tiny["tolerance"] == pytest.approx(ref["tolerance"] * 0.001)
        assert large["tolerance"] == pytest.approx(ref["tolerance"] * 1_000)
        assert ref["passed"] == tiny["passed"] == large["passed"]


def test_logistic_baseline_reports_l1_in_name_metadata_and_equation() -> None:
    df = _study()
    model = LogisticBaseline(track_carbon=False).fit(df[["x"]], df.t)
    assert model.name == "Baseline_L1LogisticRegression"
    assert model.metadata_.hyperparameters["regularization"] == "L1 (lasso)"
    eq = ModelEquationExtractor.extract(model)
    assert eq.model_name == model.name
    assert any("L1 (lasso)" in note for note in eq.explanation_notes)


def test_typed_validation_retains_actionable_details() -> None:
    with pytest.raises(FeatureEngineeringError) as exc:
        WorkbenchInputPreprocessor().fit(pd.DataFrame([[1, 2]], columns=["x", "x"]))
    msg = exc.value.to_dict(include_internal=False)
    assert msg["error_code"] == "OmniForge-FEAT-001" and msg["suggestions"]


def test_no_library_module_explicitly_raises_bare_value_error() -> None:
    root = Path(omniforge.__file__).resolve().parent
    paths = set()
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call)
                    and isinstance(node.exc.func, ast.Name) and node.exc.func.id == "ValueError"):
                paths.add(path.relative_to(root).as_posix())
    assert not paths


def test_cross_field_fairness_validation_still_uses_pydantic_errors() -> None:
    with pytest.raises(ValidationError, match="must agree with its pass flag"):
        FairnessReport(
            protected_attribute="group", passed=True, assessment_status="insufficient_evidence",
            demographic_parity_diff=0.0, disparate_impact_ratio=1.0, equalized_odds_diff=None, equal_opportunity_diff=None,
        )
