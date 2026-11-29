"""Observational drift diagnostics with model response shifts and upstream hypotheses."""

from __future__ import annotations

from datetime import UTC, datetime
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from scipy import stats

from omniforge.core.exceptions import DataValidationError
from omniforge.core.logging import get_logger
from omniforge.core.types import DriftStatus
from omniforge.evaluation.interpretability import InterpretabilityEngine
from omniforge.mlops.drift import DriftDetector, DriftReport, FeatureDriftResult

logger = get_logger(__name__)


# --------------------------------------------------------------------------- data models


class DriftedFeature(BaseModel):
    """A single drifted feature with attribution and root-cause classification."""

    column: str
    status: DriftStatus
    psi: float | None = None
    wasserstein_distance: float | None = None
    js_divergence: float | None = None
    delta_prediction: float = 0.0  # prediction-shift attribution (Delta-SHAP style)
    abs_delta_prediction: float = 0.0
    is_root_cause: bool = False
    is_symptom: bool = False
    root_cause_confidence: float = 0.0  # Legacy field for a heuristic ranking score.
    upstream_ancestors: list[str] = Field(default_factory=list)
    downstream_descendants: list[str] = Field(default_factory=list)
    remediation: str = ""


class RootCauseReport(BaseModel):
    """Dataset-level drift diagnostics. Graph directions and rankings are heuristic."""

    overall_status: DriftStatus
    n_reference: int = 0
    n_current: int = 0
    drifted_features: list[DriftedFeature] = Field(default_factory=list)
    root_causes: list[str] = Field(default_factory=list)
    symptoms: list[str] = Field(default_factory=list)
    dag_edges: list[list[str]] = Field(default_factory=list)  # [parent, child] pairs
    graph_method: str = "partial_correlation_with_heuristic_orientation"
    root_cause_score_method: str = "heuristic_drift_attribution_and_graph_position"
    prediction_shift: float | None = None
    prediction_response: str | None = None
    attributed_prediction_shift: float | None = None
    total_attribution: float = 0.0
    remediation_prescriptions: list[str] = Field(default_factory=list)
    evaluated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


# --------------------------------------------------------------------------- causal discovery


class CausalDiscovery:
    """Constraint-based structural DAG discovery (PC-style skeleton + orientation).

    Learns a parent-set DAG from observational tabular data using first-order partial
    correlation conditional-independence tests (PC skeleton), then orients edges using
    a temporal column when available or deterministic stability/naming heuristics.
    The parent map represents upstream hypotheses from an observational sample.
    """

    def __init__(
        self,
        *,
        alpha: float = 0.05,
        max_cond_set_size: int = 2,
        random_seed: int = 42,
    ) -> None:
        self.alpha = float(np.clip(alpha, 0.001, 0.2))
        self.max_cond_set_size = max(0, int(max_cond_set_size))
        self.random_seed = int(random_seed)

    # -- partial correlation CI test -------------------------------------------
    @staticmethod
    def _partial_corr(
        df: pd.DataFrame, x: str, y: str, cond_cols: list[str]
    ) -> tuple[float, float]:
        """Return (partial_correlation, p_value) of x vs y controlling for cond_cols."""
        data = df[[x, y, *cond_cols]].to_numpy(dtype=float, na_value=np.nan)
        data = data[np.isfinite(data).all(axis=1)]
        n = len(data)
        if n < 4:
            return 0.0, 1.0
        outcomes = data[:, :2]
        outcomes = outcomes - outcomes.mean(axis=0)
        effective_controls = 0
        if cond_cols:
            controls = data[:, 2:]
            controls = controls - controls.mean(axis=0)
            scale = np.linalg.norm(controls, axis=0)
            controls = controls[:, scale > 0] / scale[scale > 0]
            if controls.shape[1]:
                coefficients, _, effective_controls, _ = np.linalg.lstsq(controls, outcomes, rcond=None)
                outcomes = outcomes - controls @ coefficients
        rx, ry = outcomes.T
        sx = float(np.std(rx, ddof=1))
        sy = float(np.std(ry, ddof=1))
        if sx <= 1e-12 or sy <= 1e-12:
            return 0.0, 1.0
        r = float(np.corrcoef(rx, ry)[0, 1])
        r = float(np.clip(r, -1.0, 1.0))
        # t-statistic for partial correlation
        df_resid = n - effective_controls - 2
        if df_resid < 1:
            return r, 1.0
        if abs(r) == 1.0:
            return r, 0.0
        t_stat = r * np.sqrt(df_resid / (1.0 - r * r))
        p_val = 2.0 * stats.t.sf(abs(t_stat), df_resid)
        return r, float(p_val)

    @staticmethod
    def _rolling_window_drift_onset(
        df: pd.DataFrame, time_col: str, col: str, n_windows: int = 5, psi_threshold: float = 0.10
    ) -> int | None:
        """Return the earliest time-window index where ``col`` first drifts vs baseline.

        Splits the temporally-sorted frame into ``n_windows`` consecutive windows,
        computes PSI of each later window against the first (baseline) window, and
        returns the index of the first window whose PSI >= ``psi_threshold``.
        Returns ``None`` if no window drifts (or if there are too few rows).
        Lower index = earlier shift = more likely upstream root cause.
        """
        sdf = df.sort_values(time_col)
        vals = pd.to_numeric(sdf[col], errors="coerce").dropna()
        if len(vals) < max(10, n_windows * 2):
            return None
        bounds = np.linspace(0, len(vals), n_windows + 1).astype(int)
        baseline = vals.iloc[bounds[0] : bounds[1]].to_numpy(dtype=float)
        det = DriftDetector()
        baseline_df = pd.DataFrame({col: baseline})
        for w in range(1, n_windows):
            cur = vals.iloc[bounds[w] : bounds[w + 1]].to_numpy(dtype=float)
            if len(cur) < 3:
                continue
            rep = det.detect(baseline_df, pd.DataFrame({col: cur}))
            if rep.features and rep.features[0].psi is not None and rep.features[0].psi >= psi_threshold:
                return w
        return None

    def discover(
        self, df: pd.DataFrame, time_col: str | None = None
    ) -> dict[str, set[str]]:
        """Return ``{child: set of proposed parents}`` adjacency.

        Skeleton: start complete, drop edges where X ⟂ Y | S for some small S.
        Orientation: temporal column (rolling drift onset) if provided, otherwise
        deterministic stability + naming heuristics (sensor/process -> derived/KPI).
        """
        numeric_cols = [
            c
            for c in df.select_dtypes(include=[np.number]).columns
            if c != time_col and df[c].dropna().nunique() > 1
        ]
        if len(numeric_cols) < 2:
            return {c: set() for c in numeric_cols}

        cols = list(numeric_cols)

        # ---- PC skeleton -------------------------------------------------------
        edges: set[tuple[str, str]] = set()
        for i, a in enumerate(cols):
            for b in cols[i + 1 :]:
                edges.add((a, b) if a < b else (b, a))

        for cond_size in range(self.max_cond_set_size + 1):
            to_remove: set[tuple[str, str]] = set()
            for a, b in list(edges):
                others = [c for c in cols if c not in (a, b)]
                independent = False
                if len(others) >= cond_size:
                    for cond_set in combinations(others, cond_size):
                        _, p_val = self._partial_corr(df, a, b, list(cond_set))
                        if p_val >= self.alpha:
                            independent = True
                            break
                if independent:
                    to_remove.add((a, b))
            edges -= to_remove

        # ---- Orientation -------------------------------------------------------
        # Sensor/process upstream keywords -> derived/KPI downstream keywords.
        upstream_hints = (
            "temp", "pressure", "flow", "voltage", "current", "level", "ph",
            "ph_value", "rate", "speed", "vibration", "load", "torque", "signal",
            "raw", "sensor", "input", "feed", "inlet", "outlet",
        )
        downstream_hints = (
            "ratio", "diff", "delta", "change", "score", "index", "kpi",
            "efficiency", "yield", "quality", "output", "result", "prediction",
            "target", "label", "flag", "alert", "anomaly",
        )

        def upstream_score(col: str) -> float:
            c = col.lower()
            score = 0.0
            for hint in upstream_hints:
                if hint in c:
                    score += 1.0
            for hint in downstream_hints:
                if hint in c:
                    score -= 1.0
            return score

        # Temporal drift onset: earlier shifting feature is upstream (root cause).
        onset: dict[str, int | None] = {}
        if time_col and time_col in df.columns:
            for c in cols:
                onset[c] = self._rolling_window_drift_onset(df, time_col, c)

        # Drift magnitude: higher shift = more likely upstream source of change.
        drift: dict[str, float] = {}
        if not (time_col and time_col in df.columns):
            drift = {c: float(df[c].std(ddof=1)) if df[c].notna().sum() > 1 else 0.0 for c in cols}
        else:
            try:
                sdf = df.sort_values(time_col)
                n = len(sdf)
                third = max(1, n // 3)
                early = sdf.iloc[:third]
                late = sdf.iloc[-third:]
                det = DriftDetector()
                for c in cols:
                    rep = det.detect(early[[c]], late[[c]])
                    drift[c] = (
                        float(rep.features[0].psi)
                        if rep.features and rep.features[0].psi is not None
                        else 0.0
                    )
            except Exception:  # pragma: no cover - defensive
                drift = {c: float(df[c].std()) for c in cols}

        parents: dict[str, set[str]] = {c: set() for c in cols}
        for a, b in sorted(edges):
            sa, sb = upstream_score(a), upstream_score(b)
            oa, ob = onset.get(a), onset.get(b)
            da, db = drift.get(a, 0.0), drift.get(b, 0.0)
            # 1) Use relative temporal drift onset when available.
            if oa is not None and ob is not None and oa != ob:
                parent, child = (a, b) if oa < ob else (b, a)
            elif oa is not None and ob is None:
                parent, child = a, b  # a shifts, b does not -> a upstream
            elif ob is not None and oa is None:
                parent, child = b, a
            # 2) Fall back to drift magnitude (higher shift = more likely source).
            elif da != db:
                parent, child = (a, b) if da > db else (b, a)
            # 3) Fall back to naming heuristics.
            elif sa > sb:
                parent, child = a, b
            elif sb > sa:
                parent, child = b, a
            else:
                # Exact tie: deterministic by name.
                parent, child = a, b
            parents[child].add(parent)
            logger.debug(
                "root_cause_edge_oriented", parent=parent, child=child,
                upstream_score_a=sa, upstream_score_b=sb, onset_a=oa, onset_b=ob,
                drift_a=round(da, 4), drift_b=round(db, 4),
            )

        # ---- Cycle detection & removal -----------------------------------------
        # Break any cycles introduced by conflicting heuristics: remove the edge
        # with the weakest orientation signal (smallest |drift_a - drift_b|).
        parents = self._break_cycles(parents, drift)
        return parents

    @staticmethod
    def _break_cycles(
        parents: dict[str, set[str]],
        drift: dict[str, float],
    ) -> dict[str, set[str]]:
        """Remove edges that create cycles in the parent map.

        Iteratively detects cycles via DFS and removes the edge with the weakest
        orientation signal (smallest absolute drift difference) to break it.
        Returns a cycle-free parent map.
        """
        parents = {c: set(ps) for c, ps in parents.items()}

        def _find_cycle() -> list[tuple[str, str]] | None:
            """Return a list of edges (parent, child) forming a cycle, or None."""
            WHITE, GRAY, BLACK = 0, 1, 2
            color = {c: WHITE for c in parents}
            parent_edge: dict[str, str] = {}

            def dfs(node: str) -> list[tuple[str, str]] | None:
                color[node] = GRAY
                for child in sorted(parents[node]):
                    if color.get(child, WHITE) == GRAY:
                        # Cycle detected: reconstruct edges from child back to node.
                        cycle_edges: list[tuple[str, str]] = [(child, node)]
                        cur = node
                        while cur != child:
                            prev = parent_edge.get(cur)
                            if prev is None or prev not in parents:
                                break
                            cycle_edges.append((cur, prev))
                            cur = prev
                        return cycle_edges
                    if color.get(child, WHITE) == WHITE:
                        parent_edge[child] = node
                        result = dfs(child)
                        if result is not None:
                            return result
                color[node] = BLACK
                return None

            for start in sorted(parents):
                if color[start] == WHITE:
                    result = dfs(start)
                    if result is not None:
                        return result
            return None

        while True:
            cycle = _find_cycle()
            if cycle is None:
                break
            # Remove the edge with the weakest orientation signal.
            weakest_edge = min(
                cycle,
                key=lambda e: (abs(drift.get(e[0], 0.0) - drift.get(e[1], 0.0)), e),
            )
            p, c = weakest_edge
            parents[c].discard(p)
        return parents

    # -- ancestor traversal ------------------------------------------------------
    @staticmethod
    def upstream_ancestors(
        parents: dict[str, set[str]], node: str, visited: set[str] | None = None
    ) -> set[str]:
        """All upstream ancestors of ``node`` in the parent map."""
        if visited is None:
            visited = set()
        anc: set[str] = set()
        stack = list(parents.get(node, set()))
        while stack:
            p = stack.pop()
            if p in visited or p in anc:
                continue
            visited.add(p)
            anc.add(p)
            stack.extend(parents.get(p, set()))
        return anc

    @staticmethod
    def downstream_descendants(
        parents: dict[str, set[str]], node: str, visited: set[str] | None = None
    ) -> set[str]:
        """All downstream descendants of ``node`` (reverse traversal)."""
        if visited is None:
            visited = set()
        # Build children map once
        children: dict[str, set[str]] = {}
        for child, par_set in parents.items():
            for p in par_set:
                children.setdefault(p, set()).add(child)
        desc: set[str] = set()
        stack = list(children.get(node, set()))
        while stack:
            c = stack.pop()
            if c in visited or c in desc:
                continue
            visited.add(c)
            desc.add(c)
            stack.extend(children.get(c, set()))
        return desc


# --------------------------------------------------------------------------- root-cause analyzer


class DriftRootCauseAnalyzer:
    """End-to-end drift diagnostics and root-cause hypothesis ranking.

    Pipeline:
      1. DriftDetector on reference vs current -> per-feature drift (PSI/Wasserstein)
      2. Prediction-shift attribution (Delta-SHAP style feature replacement)
      3. CausalDiscovery DAG + upstream-ancestor traversal
      4. Classify each drifted feature as root-cause (source, no drifted ancestors)
         or symptom (downstream, has drifted ancestors)
      5. Emit remediation prescriptions
    """

    def __init__(
        self,
        *,
        random_seed: int = 42,
        psi_warning: float = 0.10,
        psi_critical: float = 0.25,
        max_cond_set_size: int = 2,
    ) -> None:
        self.random_seed = int(random_seed)
        self.psi_warning = psi_warning
        self.psi_critical = psi_critical
        self.max_cond_set_size = max_cond_set_size

    def analyze(
        self,
        reference_df: pd.DataFrame,
        current_df: pd.DataFrame,
        *,
        model: Any | None = None,
        feature_cols: list[str] | None = None,
        target_col: str | None = None,
        time_col: str | None = None,
    ) -> RootCauseReport:
        """Run the full drift -> attribution -> root-cause pipeline.

        Returns a :class:`RootCauseReport` with root-cause / symptom classification
        and remediation prescriptions.
        """
        # ---- feature selection -----------------------------------------------
        all_cols = [c for c in reference_df.columns if c in current_df.columns]
        if feature_cols is not None:
            feat_cols = [c for c in feature_cols if c in all_cols]
        else:
            feat_cols = [c for c in all_cols if c != target_col and c != time_col]
        if not feat_cols:
            raise DataValidationError(
                "No shared feature columns between reference and current.",
                suggestions=["Load the reference dataset and select shared feature columns."],
            )

        ref = reference_df[feat_cols].copy()
        cur = current_df[feat_cols].copy()

        # ---- Step 1: Drift detection -----------------------------------------
        det = DriftDetector(psi_warning=self.psi_warning, psi_critical=self.psi_critical)
        drift_report: DriftReport = det.detect(ref, cur)
        drift_map: dict[str, FeatureDriftResult] = {f.column: f for f in drift_report.features}

        # Score both complete populations separately from sampled SHAP estimates.
        prediction_shift = None
        response_kind = None
        if model is not None and not ref.empty and not cur.empty:
            try:
                before, kind = InterpretabilityEngine.prediction_response(model, ref)
                after, after_kind = InterpretabilityEngine.prediction_response(model, cur)
                if (
                    kind == after_kind and before.shape == (len(ref),) and after.shape == (len(cur),)
                    and np.isfinite(before).all() and np.isfinite(after).all()
                ):
                    prediction_shift = round(float(after.mean() - before.mean()), 6)
                    response_kind = kind
            except Exception as exc:
                logger.warning("root_cause_prediction_shift_unavailable", error_type=type(exc).__name__)

        attributions: dict[str, float] = {}
        n_attr = min(len(ref), len(cur), 8)
        drifted_cols = [
            f.column for f in drift_report.features if f.status in (DriftStatus.WARNING, DriftStatus.CRITICAL)
        ]
        if model is not None and n_attr and drifted_cols:
            try:
                interp = InterpretabilityEngine(random_seed=self.random_seed)
                # Mean SHAP attribution per feature on reference vs current samples.
                ref_sample = ref.sample(n=n_attr, random_state=self.random_seed)
                cur_sample = cur.sample(n=n_attr, random_state=self.random_seed + 1)

                def _mean_attrs(sample_df: pd.DataFrame) -> dict[str, float]:
                    agg: dict[str, list[float]] = {c: [] for c in feat_cols}
                    for _, row in sample_df.iterrows():
                        inst = row.to_frame().T
                        shap_local = interp.explain_shap_local(
                            model, ref, inst, n_samples=32
                        )
                        for col, val in shap_local.get("attributions", {}).items():
                            if col in agg:
                                agg[col].append(float(val))
                    return {c: float(np.mean(v)) if v else 0.0 for c, v in agg.items()}

                attrs_ref = _mean_attrs(ref_sample)
                attrs_cur = _mean_attrs(cur_sample)
                for col in drifted_cols:
                    attributions[col] = round(
                        float(attrs_cur.get(col, 0.0) - attrs_ref.get(col, 0.0)), 6
                    )
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("root_cause_attribution_skipped", error_type=type(exc).__name__)

        # ---- Step 3: CausalDiscovery DAG -------------------------------------
        cd = CausalDiscovery(
            alpha=0.05, max_cond_set_size=self.max_cond_set_size, random_seed=self.random_seed
        )
        graph_cols = feat_cols
        if time_col is not None and time_col in all_cols and time_col not in feat_cols:
            graph_cols = [*feat_cols, time_col]
        parents = cd.discover(
            pd.concat([reference_df[graph_cols], current_df[graph_cols]], ignore_index=True), time_col=time_col
        )

        dag_edges: list[list[str]] = []
        for child, par_set in parents.items():
            for p in sorted(par_set):
                dag_edges.append([p, child])

        # ---- Step 4: Root-cause / symptom classification ---------------------
        drifted_set = set(drifted_cols)

        feature_details: list[DriftedFeature] = []
        for fres in drift_report.features:
            col = fres.column
            if col not in feat_cols:
                continue
            ancestors = CausalDiscovery.upstream_ancestors(parents, col)
            drifted_ancestors = ancestors & drifted_set
            descendants = CausalDiscovery.downstream_descendants(parents, col)
            drifted_descendants = descendants & drifted_set

            psi = fres.psi if fres.psi is not None else 0.0
            drift_strength = min(abs(psi), 1.0)  # normalize to [0,1]
            attribution_strength = min(abs(attributions.get(col, 0.0)), 1.0)

            is_root = (
                col in drifted_set
                and len(drifted_ancestors) == 0
                and len(drifted_descendants) > 0
            )
            is_symptom = (
                col in drifted_set
                and len(drifted_ancestors) > 0
            )
            # A drifted source with no descendants is still a root cause (isolated source).
            if col in drifted_set and not drifted_ancestors and not drifted_descendants:
                is_root = True

            # Confidence: combine drift magnitude, attribution strength, and DAG position.
            n_ancestors = len(drifted_ancestors)
            n_descendants = len(drifted_descendants)
            if is_root and n_descendants > 0:
                # Root cause with downstream effects: high confidence.
                confidence = min(0.5 + 0.3 * drift_strength + 0.2 * attribution_strength, 1.0)
            elif is_root and n_descendants == 0:
                # Isolated source: moderate confidence (no downstream confirmation).
                confidence = min(0.4 + 0.3 * drift_strength + 0.2 * attribution_strength, 1.0)
            elif is_symptom:
                # Symptom: confidence increases with number of drifted ancestors.
                confidence = min(0.5 + 0.2 * min(n_ancestors, 3) / 3.0 + 0.2 * drift_strength, 1.0)
            else:
                confidence = 0.0

            d = DriftedFeature(
                column=col,
                status=fres.status,
                psi=fres.psi,
                wasserstein_distance=fres.wasserstein_distance,
                js_divergence=fres.js_divergence,
                delta_prediction=round(attributions.get(col, 0.0), 6),
                abs_delta_prediction=round(abs(attributions.get(col, 0.0)), 6),
                is_root_cause=is_root,
                is_symptom=is_symptom,
                root_cause_confidence=round(confidence, 4),
                upstream_ancestors=sorted(ancestors),
                downstream_descendants=sorted(drifted_descendants),
                remediation="",
            )
            feature_details.append(d)

        root_causes = sorted(f.column for f in feature_details if f.is_root_cause)
        symptoms = sorted(f.column for f in feature_details if f.is_symptom)

        # ---- Step 5: Remediation prescriptions -------------------------------
        prescriptions: list[str] = []
        if drift_report.overall_status == DriftStatus.UNKNOWN:
            prescriptions.append("Feature drift could not be assessed. Provide enough reference and current observations.")
        elif not drifted_cols:
            prescriptions.append("No material drift detected; no remediation required.")
        else:
            # Build a lookup for confidence by column.
            conf_lookup = {f.column: f.root_cause_confidence for f in feature_details}
            for rc in root_causes:
                drift_result: FeatureDriftResult | None = drift_map.get(rc)
                psi_str = (
                    f"PSI={drift_result.psi:.3f}"
                    if drift_result is not None and drift_result.psi is not None
                    else "PSI=n/a"
                )
                attr = attributions.get(rc, 0.0)
                conf = conf_lookup.get(rc, 0.0)
                conf_str = f"heuristic score={conf:.2f}"
                prescriptions.append(
                    f"ROOT CAUSE HYPOTHESIS '{rc}' ({psi_str}, {conf_str}): investigate upstream "
                    f"sensor/source feed for '{rc}' (attributed prediction shift "
                    f"{attr:+.4f}); check calibration, sensor drift, or upstream ETL change."
                )
            for sym in symptoms:
                anc = ", ".join(
                    sorted(CausalDiscovery.upstream_ancestors(parents, sym) & drifted_set)
                )
                conf = conf_lookup.get(sym, 0.0)
                conf_str = f"heuristic score={conf:.2f}"
                prescriptions.append(
                    f"POTENTIAL SYMPTOM '{sym}' ({conf_str}): examine its association with "
                    f"proposed upstream features [{anc}] before choosing a repair."
                )
            if not root_causes and drifted_cols:
                prescriptions.append(
                    "Drift detected but no clear upstream root cause isolated; "
                    "inspect all drifted features for shared upstream source changes."
                )

        total_attribution = float(sum(abs(v) for v in attributions.values()))
        return RootCauseReport(
            overall_status=drift_report.overall_status,
            n_reference=int(len(ref)),
            n_current=int(len(cur)),
            drifted_features=feature_details,
            root_causes=root_causes,
            symptoms=symptoms,
            dag_edges=dag_edges,
            prediction_shift=prediction_shift,
            prediction_response=response_kind,
            attributed_prediction_shift=round(sum(attributions.values()), 6) if attributions else None,
            total_attribution=round(total_attribution, 6),
            remediation_prescriptions=prescriptions,
        )

    def analyze_workbench_state(
        self,
        state: dict[str, Any],
        *,
        current_df: pd.DataFrame | None = None,
        target_col: str | None = None,
    ) -> RootCauseReport:
        """Convenience: analyze drift using the workbench reference dataset and active model.

        Uses ``state['uap_df']`` as reference, ``current_df`` (or state's analysis frame) as
        current, and the active champion model for prediction-shift attribution.
        """
        ref_df = state.get("uap_df")
        if not isinstance(ref_df, pd.DataFrame) or ref_df.empty:
            raise DataValidationError(
                "No reference dataset in workbench state (load Studio 01 first).",
                suggestions=["Load the reference dataset and select shared feature columns."],
            )
        if current_df is None:
            from omniforge.api import workbench as wb

            current_df = wb.get_analysis_dataframe(state, ref_df)
        model = state.get("uap_active_model")
        feat_cols = list(state.get("uap_active_feature_cols") or [])
        if not feat_cols:
            feat_cols = [c for c in ref_df.columns if c != target_col]
        return self.analyze(
            ref_df, current_df, model=model, feature_cols=feat_cols, target_col=target_col
        )
