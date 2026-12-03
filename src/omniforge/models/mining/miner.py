"""Enterprise Data Mining Suite: Association Rule Mining (Apriori), Subgroup Discovery & Manifold Projection."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.manifold import MDS, TSNE, Isomap, SpectralEmbedding
from sklearn.preprocessing import StandardScaler

from omniforge.core.exceptions import DataValidationError
from omniforge.core.logging import get_logger
from omniforge.core.performance import compact_scatter_payload, smart_sample_df
from omniforge.core.utils import to_json_safe

logger = get_logger(__name__)


def _confirm_rules(
    rules: list[dict[str, Any]],
    rule_items: list[tuple[tuple[int, ...], int]],
    validation_masks: list[np.ndarray | None],
    validation_rows: int | None,
    family: str,
) -> None:
    from omniforge.eda.statistics import StatisticalAnalyzer

    p_values: list[float] = []
    for rule, (antecedent, consequent) in zip(rules, rule_items, strict=True):
        p_value = None
        status = "exploratory_only" if validation_rows is None else "validation_unavailable"
        antecedent_masks = [validation_masks[index] for index in antecedent] if validation_rows else []
        observed_masks = [mask for mask in antecedent_masks if mask is not None]
        right = validation_masks[consequent] if validation_rows else None
        if validation_rows and right is not None and len(observed_masks) == len(antecedent):
            left = np.logical_and.reduce(observed_masks)
            left_count = int(np.count_nonzero(left))
            right_count = int(np.count_nonzero(right))
            if 0 < left_count < validation_rows and 0 < right_count < validation_rows:
                joint_count = int(np.count_nonzero(left & right))
                p_value = float(stats.hypergeom.sf(joint_count - 1, validation_rows, right_count, left_count))
                status = "tested_on_independent_validation"
        p_values.append(1.0 if p_value is None else p_value)
        rule.update(
            inference_status=status,
            p_value=p_value,
            holm_adjusted_p_value=None,
            significant=None,
            validation_rows=validation_rows,
            correction_family=family if validation_rows is not None else None,
            correction_family_size=len(rules) if validation_rows is not None else None,
        )
    if validation_rows is not None:
        adjusted = StatisticalAnalyzer.adjust_p_values(p_values, method="holm")
        for rule, adjusted_p in zip(rules, adjusted, strict=True):
            if rule["p_value"] is not None:
                rule["holm_adjusted_p_value"] = adjusted_p
                rule["significant"] = adjusted_p <= 0.05


class AssociationRuleMiner:
    """Frequent Pattern & Association Rule Miner (Apriori-style) for mixed tabular datasets.

    Automatically discretizes numeric columns into readable quantile intervals (Low/Mid/High)
    and mines frequent itemsets & association rules ranked by Lift, Confidence, and Support.
    """

    def mine(
        self,
        df: pd.DataFrame,
        *,
        min_support: float = 0.08,
        min_confidence: float = 0.55,
        min_lift: float = 1.15,
        max_items: int = 24,
        max_rules: int = 50,
        validation_df: pd.DataFrame | None = None,
    ) -> dict[str, Any]:
        """Mine exploratory rules and optionally confirm them on independent validation rows.

        The caller must supply untouched, independent and identically distributed validation
        observations. The validation frame must use the same schema. Missing values
        and values outside discovery quantile bounds do not match a predicate.
        Discovery predicates and all candidates are frozen before testing for positive
        association at familywise alpha 0.05.
        """
        if validation_df is df:
            raise DataValidationError("Rule confirmation requires a separate independent cohort.")
        sample_df, sampled = smart_sample_df(df, max_rows=10_000)
        n = len(sample_df)
        scope: dict[str, Any] = {
            "source_rows": len(df),
            "transaction_rows": n,
            "row_selection": "uniform_without_replacement_seed_42" if sampled else "all_rows",
            "source_columns": len(df.columns),
            "visited_columns": [],
            "categorical_level_limit": 4,
            "item_limit": max_items,
            "pair_seed_limit_for_triples": 120,
            "interpretation": "exploratory",
            "rule_inference": "independent_validation_holm" if validation_df is not None else "exploratory_only",
        }
        if n < 10:
            return {"analysis_scope": scope, "n_transactions": n, "frequent_itemsets": [], "rules": [], "summary": "Insufficient rows for rule mining."}

        # Build binary item matrix from top categoricals + discretized numerics
        item_cols: dict[tuple[str, str], np.ndarray] = {}
        validation_items: dict[tuple[str, str], np.ndarray] = {}

        def register(
            item: tuple[str, str], mask: pd.Series, validation_mask: pd.Series | None
        ) -> None:
            item_cols[item] = mask.to_numpy(dtype=bool, na_value=False)
            if validation_mask is not None:
                validation_items[item] = validation_mask.to_numpy(dtype=bool, na_value=False)
        for column_index, col in enumerate(list(sample_df.columns)[:16]):
            if len(item_cols) >= max_items:
                break
            scope["visited_columns"].append(col)
            ser = sample_df[col]
            validation = validation_df[col] if validation_df is not None and col in validation_df else None
            if pd.api.types.is_numeric_dtype(ser):
                validation_numeric = (
                    pd.to_numeric(validation, errors="coerce").replace([np.inf, -np.inf], np.nan)
                    if validation is not None
                    else None
                )
                clean = pd.to_numeric(ser, errors="coerce").replace([np.inf, -np.inf], np.nan)
                if clean.nunique(dropna=True) <= 2:
                    vals = clean.dropna().unique()
                    for v in vals[:2]:
                        register(
                            (col, str(v)), clean.eq(v),
                            validation_numeric.eq(v) if validation_numeric is not None else None,
                        )
                elif clean.notna().sum() >= 10:
                    try:
                        q_raw, breaks = pd.qcut(clean, q=3, duplicates="drop", retbins=True)
                        n_bins = len(q_raw.cat.categories)
                        if n_bins >= 2:
                            lvl_labels = ["Low", "High"] if n_bins == 2 else ["Low", "Mid", "High"][:n_bins]
                            q = q_raw.cat.rename_categories(lvl_labels)
                            validation_binned = (
                                pd.cut(validation_numeric, breaks, labels=lvl_labels, include_lowest=True)
                                if validation_numeric is not None else None
                            )
                            for lvl in q.cat.categories:
                                register(
                                    (col, str(lvl)), q == lvl,
                                    validation_binned == lvl if validation_binned is not None else None,
                                )
                        else:
                            # Heavily tied/zero-inflated numeric column: split around median/mode boundary
                            med_v = float(clean.median())
                            low_mask = clean.le(med_v)
                            high_mask = clean.gt(med_v)
                            if low_mask.any() and high_mask.any():
                                register(
                                    (col, "Low"), low_mask,
                                    validation_numeric.le(med_v) if validation_numeric is not None else None,
                                )
                                register(
                                    (col, "High"), high_mask,
                                    validation_numeric.gt(med_v) if validation_numeric is not None else None,
                                )
                    except Exception as exc:
                        # Dataset headers and exception messages may contain private content.
                        logger.warning(
                            "association_binning_failed",
                            column_index=column_index,
                            error_type=type(exc).__name__,
                            fallback="continue_mining",
                        )
            else:
                levels = ser.astype("string")
                top_cats = levels.value_counts().head(4)
                validation_levels = validation.astype("string") if validation is not None else None
                for cat_val, cnt in top_cats.items():
                    if cnt / n >= min_support:
                        register(
                            (col, str(cat_val)), levels.eq(cat_val),
                            validation_levels.eq(cat_val) if validation_levels is not None else None,
                        )

        if len(item_cols) < 2:
            return {"analysis_scope": scope, "n_transactions": n, "frequent_itemsets": [], "rules": [], "summary": "Not enough frequent items found."}

        items = list(item_cols)[:max_items]
        labels = [f"{column}={value}" for column, value in items]
        mat = np.column_stack([item_cols[item] for item in items])

        # Level 1 frequent itemsets
        supp1 = mat.mean(axis=0)
        freq1: dict[tuple[int, ...], float] = {
            (i,): float(supp1[i]) for i in range(len(items)) if float(supp1[i]) >= min_support
        }
        idx1 = [k[0] for k in freq1]

        # Level 2 frequent itemsets
        freq2: dict[tuple[int, ...], float] = {}
        for i, j in combinations(idx1, 2):
            # Exclude mutually exclusive levels from the same base feature
            if items[i][0] == items[j][0]:
                continue
            s = float(np.mean(mat[:, i] & mat[:, j]))
            if s >= min_support:
                freq2[(i, j)] = s

        # Level 3 frequent itemsets (from frequent pairs)
        freq3: dict[tuple[int, ...], float] = {}
        top_pairs = sorted(freq2.items(), key=lambda kv: kv[1], reverse=True)[:120]
        seen3: set[tuple[int, int, int]] = set()
        for (i, j), _ in top_pairs:
            for k in idx1:
                if k <= j:
                    continue
                if items[k][0] in {items[i][0], items[j][0]}:
                    continue
                trip = (i, j, k)
                if trip in seen3:
                    continue
                if (i, k) not in freq2 or (j, k) not in freq2:
                    continue
                seen3.add(trip)
                s = float(np.mean(mat[:, i] & mat[:, j] & mat[:, k]))
                if s >= min_support:
                    freq3[trip] = s

        all_freq = {**freq1, **freq2, **freq3}
        rules: list[dict[str, Any]] = []
        rule_items: list[tuple[tuple[int, ...], int]] = []

        # Generate rules from 2-itemsets and 3-itemsets
        for itemset, supp_ab in {**freq2, **freq3}.items():
            for cons_idx in itemset:
                ant = tuple(x for x in itemset if x != cons_idx)
                supp_a = all_freq.get(ant)
                supp_b = freq1.get((cons_idx,))
                if not supp_a or not supp_b:
                    continue
                conf = supp_ab / max(supp_a, 1e-12)
                lift = conf / max(supp_b, 1e-12)
                if conf < min_confidence or lift < min_lift:
                    continue
                leverage = supp_ab - supp_a * supp_b
                if conf < 1.0:
                    conviction = (1.0 - supp_b) / (1.0 - conf)
                    conviction_status = "finite"
                else:
                    conviction = None
                    conviction_status = "undefined" if supp_b == 1.0 else "infinite"
                ant_str = " AND ".join(labels[x] for x in ant)
                cons_str = labels[cons_idx]
                cnt_ab = int(round(supp_ab * n))
                rule_items.append((ant, cons_idx))
                rules.append(
                    {
                        "antecedent": ant_str,
                        "consequent": cons_str,
                        "rule": f"IF {ant_str}  ⇒  {cons_str}",
                        "support": round(supp_ab, 4),
                        "confidence": round(conf, 4),
                        "lift": round(lift, 4),
                        "leverage": round(leverage, 4),
                        "conviction": conviction,
                        "conviction_status": conviction_status,
                        "count": cnt_ab,
                        "antecedent_items": [{"column": items[x][0], "value": items[x][1]} for x in ant],
                        "consequent_item": {"column": items[cons_idx][0], "value": items[cons_idx][1]},
                    }
                )

        _confirm_rules(
            rules, rule_items, [validation_items.get(item) for item in items],
            len(validation_df) if validation_df is not None else None,
            "tabular_discovery_rule_candidates",
        )

        rules.sort(key=lambda r: (r["lift"], r["confidence"], r["support"]), reverse=True)
        itemsets_out = [
            {
                "itemset": " + ".join(labels[x] for x in k),
                "items": [{"column": items[x][0], "value": items[x][1]} for x in k],
                "size": len(k),
                "support": round(v, 4),
                "count": int(round(v * n)),
            }
            for k, v in sorted(all_freq.items(), key=lambda kv: (len(kv[0]), kv[1]), reverse=True)[:40]
        ]

        logger.info("association_rules_mined", transactions=n, rules=len(rules[:max_rules]))
        return dict(
            to_json_safe(
                {
                    "analysis_scope": scope,
                    "n_transactions": n,
                    "n_rule_candidates_before_display_limit": len(rules),
                    "n_items_evaluated": len(items),
                    "n_frequent_itemsets": len(all_freq),
                    "frequent_itemsets": itemsets_out,
                    "rules": rules[:max_rules],
                    "summary": f"Discovered {len(rules[:max_rules])} strong association rules (min support={min_support:.2f}, confidence={min_confidence:.2f}, lift>={min_lift:.2f}).",
                }
            )
        )


    @staticmethod
    def mine_transactions(
        df: pd.DataFrame,
        transaction_col: str,
        item_col: str,
        *,
        min_support: float = 0.05,
        min_confidence: float = 0.4,
        min_lift: float = 1.0,
        max_rules: int = 50,
        validation_df: pd.DataFrame | None = None,
    ) -> dict[str, Any]:
        """Mine basket rules and optionally confirm on untouched, IID validation baskets.

        Each transaction in either frame represents a single observation. The caller
        must ensure the validation baskets are independent of the discovery baskets.
        """
        if validation_df is df:
            raise DataValidationError("Rule confirmation requires a separate independent cohort.")
        from collections import Counter
        from itertools import combinations

        if transaction_col not in df.columns or item_col not in df.columns:
            raise DataValidationError(
                f"Columns '{transaction_col}' and '{item_col}' must exist in DataFrame.",
                suggestions=["Check the required transaction/item columns or numeric projection features."],
            )
        def baskets(frame: pd.DataFrame) -> pd.Series:
            return (
                frame[[transaction_col, item_col]]
                .dropna()
                .groupby(transaction_col)[item_col]
                .apply(lambda values: frozenset(str(value) for value in values))
            )

        grouped = baskets(df)
        validation_baskets = (
            baskets(validation_df)
            if validation_df is not None and {transaction_col, item_col}.issubset(validation_df.columns)
            else None
        )
        n_tx = len(grouped)
        if n_tx == 0:
            return {"n_transactions": 0, "rules": [], "n_rules": 0}

        item_counts: Counter[str] = Counter()
        for basket in grouped:
            for it in basket:
                item_counts[it] += 1

        freq_1 = {it: cnt / n_tx for it, cnt in item_counts.items() if (cnt / n_tx) >= min_support}
        freq_items = sorted(freq_1.keys())
        item_indices = {item: index for index, item in enumerate(freq_items)}
        pair_counts: Counter[tuple[str, str]] = Counter()
        for basket in grouped:
            present = sorted(it for it in basket if it in freq_1)
            for a, b in combinations(present, 2):
                pair_counts[(a, b)] += 1

        rules: list[dict[str, Any]] = []
        rule_items: list[tuple[tuple[int, ...], int]] = []
        for (a, b), cnt in pair_counts.items():
            sup_ab = cnt / n_tx
            if sup_ab < min_support:
                continue
            sup_a, sup_b = freq_1[a], freq_1[b]
            for ant, con, s_ant, s_con in ((a, b, sup_a, sup_b), (b, a, sup_b, sup_a)):
                conf = sup_ab / max(s_ant, 1e-12)
                lift = conf / max(s_con, 1e-12)
                if conf >= min_confidence and lift >= min_lift:
                    rule_items.append(((item_indices[ant],), item_indices[con]))
                    rules.append(
                        {
                            "antecedent": [ant],
                            "consequent": [con],
                            "support": round(sup_ab, 6),
                            "confidence": round(conf, 6),
                            "lift": round(lift, 6),
                            "count": int(cnt),
                        }
                    )
        _confirm_rules(
            rules,
            rule_items,
            [
                validation_baskets.map(lambda basket, item=item: item in basket).to_numpy(dtype=bool)
                for item in freq_items
            ] if validation_baskets is not None else [],
            len(validation_baskets) if validation_baskets is not None else (0 if validation_df is not None else None),
            "transaction_discovery_rule_candidates",
        )
        rules.sort(key=lambda r: (r["lift"], r["confidence"], r["support"]), reverse=True)
        return {
            "n_transactions": int(n_tx),
            "n_frequent_1_itemsets": int(len(freq_items)),
            "rules": rules[:max_rules],
            "n_rules": int(len(rules)),
        }


@dataclass(slots=True)
class _SubgroupTarget:
    predictors: pd.DataFrame
    values: np.ndarray
    evidence: dict[str, Any]


@dataclass(slots=True)
class _SubgroupSelector:
    name: str
    feature: str
    member: np.ndarray
    observed: np.ndarray


def _group_target(
    frame: pd.DataFrame, target: str | None, positive_category: str | int | float | bool | None, minimum: int,
) -> _SubgroupTarget:
    evidence: dict[str, Any] = {
        "target": target, "source_rows": len(frame), "eligible_target_rows": 0, "excluded_target_rows": len(frame),
        "target_kind": None, "positive_category": positive_category, "metric_label": None,
        "status": "unavailable", "reason_code": "target_required", "reason": "Choose a subgroup target.",
    }
    empty = _SubgroupTarget(frame.iloc[:0], np.empty(0), evidence)
    if target is None or target not in frame:
        return empty
    raw = frame[target]
    numeric = pd.api.types.is_numeric_dtype(raw) and not pd.api.types.is_bool_dtype(raw)
    if numeric:
        numeric_values = (
            raw.to_numpy(dtype=float, na_value=np.nan)
            if not pd.api.types.is_complex_dtype(raw) else np.full(len(raw), np.nan)
        )
        valid = np.isfinite(numeric_values)
    else:
        valid = (raw.notna() & ~raw.isin([np.inf, -np.inf])).to_numpy(dtype=bool)
    work = frame.iloc[valid].drop(columns=target)
    evidence.update(
        eligible_target_rows=len(work), excluded_target_rows=len(frame) - len(work),
        target_kind="numeric" if numeric and positive_category is None else "category_event",
    )
    if not numeric and positive_category is None:
        evidence.update(
            reason_code="positive_category_required",
            reason="Specify a positive category to analyze this categorical target.",
        )
        return empty
    if len(work) < minimum:
        evidence.update(reason_code="insufficient_target_rows", reason=f"Subgroup discovery needs at least {minimum} eligible target rows.")
        return empty
    if positive_category is None:
        values = numeric_values[valid]
        label = f"Mean({target})"
    else:
        observed = raw.iloc[valid]
        selected: Any = positive_category
        if numeric:
            selected = pd.to_numeric(positive_category, errors="coerce")
        elif pd.api.types.is_bool_dtype(raw) and isinstance(positive_category, str):
            selected = {"true": True, "false": False}.get(positive_category.lower())
        values = observed.eq(selected).to_numpy(dtype=float)
        label = f"Rate({target}={positive_category})"
        if not np.any(values):
            evidence.update(reason_code="positive_category_unobserved", reason="The requested positive category is absent from eligible rows.")
            return empty
    if np.min(values) == np.max(values):
        evidence.update(reason_code="constant_target", reason="Subgroup discovery requires variation in the eligible target values.")
        return empty
    evidence.update(status="available", reason_code=None, reason=None, metric_label=label)
    return _SubgroupTarget(work, values, evidence)


def _group_selectors(
    frame: pd.DataFrame, *, minimum: int, minimum_complement: int, category_cap: int, include_tails: bool,
) -> list[_SubgroupSelector]:
    """Construct bounded, interpretable cohorts from observed predictor values."""
    selectors: list[_SubgroupSelector] = []
    for column in frame.columns[:25]:
        source = frame[column]
        numeric = pd.api.types.is_numeric_dtype(source) and not pd.api.types.is_bool_dtype(source)
        candidates: list[tuple[str, np.ndarray]] = []
        if numeric:
            if pd.api.types.is_complex_dtype(source):
                continue
            values = source.to_numpy(dtype=float, na_value=np.nan)
            observed = np.isfinite(values)
            if observed.sum() < minimum + minimum_complement:
                continue
            cuts = np.unique(np.quantile(values[observed], [0.25, 0.5, 0.75]))
            if not len(cuts) or not np.isfinite(cuts).all():
                continue
            candidates.extend([
                (f"{column} <= {float(cuts[0])!r}", values <= cuts[0]),
                (f"{column} > {float(cuts[-1])!r}", values > cuts[-1]),
            ])
            for lower, upper in zip(cuts[:-1], cuts[1:], strict=True):
                candidates.append((f"{float(lower)!r} < {column} <= {float(upper)!r}", (values > lower) & (values <= upper)))
            if include_tails:
                for boundary in cuts:
                    cut = float(boundary)
                    candidates.extend([(f"{column} <= {cut!r}", values <= cut), (f"{column} > {cut!r}", values > cut)])
        else:
            observed = (source.notna() & ~source.isin([np.inf, -np.inf])).to_numpy(dtype=bool)
            counts = source.iloc[observed].value_counts()
            levels = sorted(counts.index, key=lambda value: (-counts[value], repr(value)))[:category_cap]
            candidates = [
                (f"{column} == {value!r}", source.eq(value).to_numpy(dtype=bool, na_value=False))
                for value in levels
            ]
        seen: set[bytes] = set()
        for name, mask in candidates:
            members = mask & observed
            n_members = int(members.sum())
            if n_members < minimum or int(observed.sum()) - n_members < minimum_complement:
                continue
            signature = np.packbits(members).tobytes()
            if signature not in seen:
                seen.add(signature)
                selectors.append(_SubgroupSelector(name, str(column), members, observed))
    return selectors


class SubgroupDiscoveryMiner:
    """Exploratory screening of feature cohorts with large target contrasts."""

    def discover(
        self,
        df: pd.DataFrame,
        target_col: str,
        *,
        min_subgroup_size: int = 15,
        max_subgroups: int = 30,
        positive_category: str | int | float | bool | None = None,
    ) -> dict[str, Any]:
        """Rank eligible cohorts by weighted relative accuracy and adjust evaluable tests."""
        minimum = max(2, min_subgroup_size)
        minimum_complement = 5
        target = _group_target(df, target_col, positive_category, max(20, minimum + minimum_complement))
        result = {
            **target.evidence, "minimum_support": minimum, "minimum_complement_size": minimum_complement,
            "inference_scope": "exploratory_screening", "subgroups": [],
        }
        if result["status"] != "available":
            return {**result, "summary": result["reason"]}

        y = target.values
        event = target.evidence["target_kind"] == "category_event"
        subgroups: list[dict[str, Any]] = []
        for selector in _group_selectors(
            target.predictors, minimum=minimum, minimum_complement=minimum_complement, category_cap=8, include_tails=False,
        ):
            in_vals = y[selector.member]
            out_vals = y[selector.observed & ~selector.member]
            n_total = len(in_vals) + len(out_vals)
            sub_mean = float(np.mean(in_vals))
            baseline = float(np.mean(y[selector.observed]))
            diff = sub_mean - baseline
            lift = sub_mean / baseline if baseline != 0.0 else None
            p_value = None
            if event:
                positives_in, positives_out = int(in_vals.sum()), int(out_vals.sum())
                p_value = float(stats.fisher_exact([
                    [positives_in, len(in_vals) - positives_in], [positives_out, len(out_vals) - positives_out],
                ]).pvalue)
            elif np.ptp(in_vals) != 0.0 or np.ptp(out_vals) != 0.0:
                candidate_p = float(stats.ttest_ind(in_vals, out_vals, equal_var=False).pvalue)
                p_value = candidate_p if np.isfinite(candidate_p) else None
            subgroups.append({
                "subgroup_rule": selector.name,
                "size": len(in_vals), "eligible_rows": n_total, "complement_size": len(out_vals),
                "excluded_predictor_rows": len(y) - n_total,
                "coverage_pct": round(len(in_vals) / n_total * 100.0, 2),
                "subgroup_value": round(sub_mean, 4), "global_value": round(baseline, 4), "delta": round(diff, 4),
                "lift": round(lift, 3) if lift is not None else None, "wracc": round(len(in_vals) / n_total * diff, 5),
                "p_value": p_value, "adjusted_p_value": None, "significant": "Unavailable",
            })

        evaluable = [row for row in subgroups if row["p_value"] is not None]
        if evaluable:
            from omniforge.eda.statistics import StatisticalAnalyzer

            adjusted = StatisticalAnalyzer.adjust_p_values([row["p_value"] for row in evaluable], method="fdr_bh")
            for row, adj_p in zip(evaluable, adjusted, strict=True):
                row.update(
                    correction_family="subgroup_candidate_tests", correction_family_size=len(evaluable),
                    p_value=round(row["p_value"], 6), adjusted_p_value=round(float(adj_p), 6),
                    significant="Yes (FDR<0.05)" if adj_p < 0.05 else "No",
                )
        subgroups.sort(key=lambda row: (
            -abs(row["wracc"]), row["adjusted_p_value"] if row["adjusted_p_value"] is not None else float("inf"), row["subgroup_rule"],
        ))
        return dict(to_json_safe({
            **result, "global_baseline": round(float(np.mean(y)), 4),
            "test_method": "fisher_exact" if event else "welch_t",
            "subgroups": subgroups[:max_subgroups],
            "summary": f"Screened observed predictor cohorts against {target.evidence['metric_label']}.",
            **({} if subgroups else {
                "status": "unavailable", "reason_code": "no_eligible_selectors",
                "reason": "No predictor cohorts met the minimum subgroup and comparison sizes.",
            }),
        }))


class ManifoldProjector:
    """2D Dimensionality Reduction & Manifold Projection (PCA, SVD, t-SNE, Isomap, MDS, Spectral)."""

    SUPPORTED_METHODS: tuple[str, ...] = ("pca", "svd", "tsne", "isomap", "mds", "spectral")

    def project(
        self,
        df: pd.DataFrame,
        *,
        method: str = "pca",
        color_col: str | None = None,
        exclude_cols: list[str] | None = None,
        max_points: int = 2500,
    ) -> dict[str, Any]:
        """Project numeric feature space into 2D coordinates with loadings/variance diagnostics."""
        m = method.lower()
        if m not in self.SUPPORTED_METHODS:
            m = "pca"
        excl = set(exclude_cols or []) | ({color_col} if color_col else set())
        num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in excl]
        if len(num_cols) < 2:
            raise DataValidationError(
                "Manifold projection requires at least 2 numeric feature columns.",
                suggestions=["Check the required transaction/item columns or numeric projection features."],
            )

        # Non-linear manifold embeddings scale O(N^2), cap sample cleanly for interactive speed
        cap = max_points if m in ("pca", "svd") else min(max_points, 700)
        sample_df, was_sampled = smart_sample_df(df, max_rows=cap, stratify_col=color_col if color_col in df.columns else None)
        X_df = sample_df[num_cols].replace([np.inf, -np.inf], np.nan)
        X_df = X_df.fillna(X_df.median(numeric_only=True).fillna(0.0))
        X_s = StandardScaler().fit_transform(X_df.to_numpy(dtype=float))

        explained: list[float] = []
        loadings: list[dict[str, Any]] = []
        if m == "pca":
            model = PCA(n_components=2, random_state=42)
            emb = model.fit_transform(X_s)
            explained = [round(float(v * 100.0), 2) for v in model.explained_variance_ratio_]
            for idx, col in enumerate(num_cols):
                loadings.append(
                    {
                        "feature": col,
                        "PC1_loading": round(float(model.components_[0, idx]), 4),
                        "PC2_loading": round(float(model.components_[1, idx]), 4),
                        "magnitude": round(float(np.hypot(model.components_[0, idx], model.components_[1, idx])), 4),
                    }
                )
            loadings.sort(key=lambda r: r["magnitude"], reverse=True)
        elif m == "svd":
            model = TruncatedSVD(n_components=2, random_state=42)
            emb = model.fit_transform(X_s)
            explained = [round(float(v * 100.0), 2) for v in model.explained_variance_ratio_]
        elif m == "tsne":
            perp = min(30.0, max(5.0, (len(X_s) - 1) / 3.0))
            emb = TSNE(n_components=2, perplexity=perp, random_state=42, init="pca", learning_rate="auto").fit_transform(X_s)
        elif m == "isomap":
            n_nb = min(12, max(3, len(X_s) - 2))
            emb = Isomap(n_components=2, n_neighbors=n_nb).fit_transform(X_s)
        elif m == "mds":
            emb = MDS(n_components=2, random_state=42, normalized_stress="auto", n_init=2, max_iter=150).fit_transform(X_s)
        else:
            n_nb = min(10, max(3, len(X_s) - 2))
            emb = SpectralEmbedding(n_components=2, n_neighbors=n_nb, random_state=42).fit_transform(X_s)

        groups = None
        if color_col and color_col in sample_df.columns:
            ser = sample_df[color_col]
            if ser.nunique(dropna=True) <= 12:
                codes = pd.Categorical(ser.fillna("Missing").astype(str)).codes
                groups = codes
            else:
                try:
                    groups = pd.qcut(pd.to_numeric(ser, errors="coerce"), q=4, labels=False, duplicates="drop").fillna(0).astype(int).to_numpy()
                except Exception:
                    groups = None

        trust: float | None = None
        if len(emb) >= 10:
            try:
                from sklearn.manifold import trustworthiness as _tw

                k_nb = min(5, max(1, len(emb) // 3))
                trust = round(float(_tw(X_s, emb, n_neighbors=k_nb)), 4)
            except Exception:
                trust = None

        scatter = compact_scatter_payload(emb[:, 0], emb[:, 1], groups=groups, max_points=cap)
        return dict(
            to_json_safe(
                {
                    "method": m.upper(),
                    "n_points": len(emb),
                    "was_sampled": was_sampled,
                    "trustworthiness": trust,
                    "explained_variance_pct": explained,
                    "total_explained_pct": round(sum(explained), 2) if explained else None,
                    "loadings": loadings[:20],
                    "scatter": scatter,
                    "x_label": f"{m.upper()} Component 1" + (f" ({explained[0]}%)" if len(explained) >= 1 else ""),
                    "y_label": f"{m.upper()} Component 2" + (f" ({explained[1]}%)" if len(explained) >= 2 else ""),
                }
            )
        )


class _FPNode:
    """Node in an FP-Tree."""

    __slots__ = ("item", "count", "parent", "children", "link")

    def __init__(self, item: str | None, count: int, parent: _FPNode | None) -> None:
        self.item = item
        self.count = count
        self.parent = parent
        self.children: dict[str, _FPNode] = {}
        self.link: _FPNode | None = None


def fp_growth_mine(
    transactions: list[list[str]],
    *,
    min_support: float = 0.05,
    min_confidence: float = 0.3,
    min_lift: float = 1.0,
    max_rules: int = 50,
) -> dict[str, Any]:
    """Mine frequent itemsets and association rules using the FP-Growth algorithm."""
    n_tx = len(transactions)
    if n_tx == 0:
        return {"n_transactions": 0, "frequent_itemsets": [], "rules": []}
    min_count = max(1, int(np.ceil(min_support * n_tx)))

    def _build_tree(
        txs: list[tuple[list[str], int]],
    ) -> tuple[_FPNode, dict[str, tuple[int, _FPNode | None]]]:
        counts: dict[str, int] = {}
        for items, mult in txs:
            for it in set(items):
                counts[it] = counts.get(it, 0) + mult
        freq = {k: v for k, v in counts.items() if v >= min_count}
        header: dict[str, tuple[int, _FPNode | None]] = {k: (v, None) for k, v in freq.items()}
        root = _FPNode(None, 0, None)
        for items, mult in txs:
            ordered = sorted([it for it in set(items) if it in freq], key=lambda x: (-freq[x], x))
            curr = root
            for it in ordered:
                if it in curr.children:
                    curr.children[it].count += mult
                else:
                    node = _FPNode(it, mult, curr)
                    curr.children[it] = node
                    cnt_h, head_node = header[it]
                    if head_node is None:
                        header[it] = (cnt_h, node)
                    else:
                        p = head_node
                        while p.link is not None:
                            p = p.link
                        p.link = node
                curr = curr.children[it]
        return root, header

    freq_itemsets: dict[frozenset[str], int] = {}

    def _mine(header: dict[str, tuple[int, _FPNode | None]], prefix: frozenset[str]) -> None:
        sorted_items = sorted(header.items(), key=lambda kv: (kv[1][0], kv[0]))
        for item, (sup, node) in sorted_items:
            new_set = prefix | {item}
            freq_itemsets[new_set] = sup
            cond_txs: list[tuple[list[str], int]] = []
            curr = node
            while curr is not None:
                path: list[str] = []
                parent = curr.parent
                while parent is not None and parent.item is not None:
                    path.append(parent.item)
                    parent = parent.parent
                if path:
                    cond_txs.append((path, curr.count))
                curr = curr.link
            if cond_txs:
                _, cond_header = _build_tree(cond_txs)
                if cond_header:
                    _mine(cond_header, new_set)

    _, root_header = _build_tree([(tx, 1) for tx in transactions])
    _mine(root_header, frozenset())

    rules: list[dict[str, Any]] = []
    for iset, sup_ab in freq_itemsets.items():
        if len(iset) < 2:
            continue
        for item in iset:
            ant = iset - {item}
            con = frozenset({item})
            sup_a = freq_itemsets.get(ant, 0)
            sup_b = freq_itemsets.get(con, 0)
            if sup_a == 0 or sup_b == 0:
                continue
            conf = sup_ab / sup_a
            s_ab = sup_ab / n_tx
            s_b = sup_b / n_tx
            lift = conf / max(s_b, 1e-12)
            if conf >= min_confidence and lift >= min_lift:
                rules.append(
                    {
                        "antecedent": sorted(ant),
                        "consequent": [item],
                        "support": round(s_ab, 6),
                        "confidence": round(conf, 6),
                        "lift": round(lift, 6),
                    }
                )
    rules.sort(key=lambda r: (r["lift"], r["confidence"], r["support"]), reverse=True)
    return {
        "n_transactions": n_tx,
        "frequent_itemsets": [
            {"items": sorted(k), "support": round(v / n_tx, 6)}
            for k, v in sorted(freq_itemsets.items(), key=lambda kv: (-kv[1], sorted(kv[0])))
        ],
        "rules": rules[:max_rules],
    }


class SequentialPatternMiner:
    """Sequential pattern mining via PrefixSpan."""

    @staticmethod
    def prefix_span(
        sequences: list[list[str]],
        *,
        min_support: float = 0.2,
        max_len: int = 4,
    ) -> list[dict[str, Any]]:
        """Discover frequent sequential patterns using PrefixSpan projected databases."""
        n_seq = len(sequences)
        if n_seq == 0:
            return []
        min_count = max(1, int(np.ceil(min_support * n_seq)))
        results: list[dict[str, Any]] = []

        def _project(prefix: list[str], db: list[list[str]]) -> None:
            if len(prefix) >= max_len:
                return
            item_counts: dict[str, int] = {}
            for seq in db:
                for it in set(seq):
                    item_counts[it] = item_counts.get(it, 0) + 1
            for it, cnt in sorted(item_counts.items(), key=lambda kv: (-kv[1], kv[0])):
                if cnt < min_count:
                    continue
                new_prefix = [*prefix, it]
                results.append(
                    {
                        "pattern": new_prefix,
                        "count": cnt,
                        "support": round(cnt / n_seq, 6),
                    }
                )
                proj_db: list[list[str]] = []
                for seq in db:
                    try:
                        idx = seq.index(it)
                        if idx + 1 < len(seq):
                            proj_db.append(seq[idx + 1 :])
                    except ValueError:
                        continue
                if proj_db:
                    _project(new_prefix, proj_db)

        _project([], sequences)
        results.sort(key=lambda r: (-r["support"], -len(r["pattern"]), r["pattern"]))
        return results


def subgroup_beam_search_report(
    df: pd.DataFrame,
    target_col: str | None,
    *,
    beam_width: int = 5,
    max_depth: int = 2,
    min_support: int = 10,
    positive_category: str | int | float | bool | None = None,
) -> dict[str, Any]:
    """Run a beam search with explicit target and predictor eligibility."""
    minimum = max(2, min_support)
    target = _group_target(df, target_col, positive_category, max(20, 2 * minimum))
    report: dict[str, Any] = {
        **target.evidence, "subgroups": [], "beam_width": beam_width, "maximum_depth": max_depth,
        "minimum_support": minimum, "minimum_complement_size": minimum, "categories_per_predictor_cap": 4,
        "predictor_cap": 25, "inference_scope": "exploratory_screening",
    }
    if report["status"] != "available":
        return report
    selectors = _group_selectors(
        target.predictors, minimum=minimum, minimum_complement=minimum, category_cap=4, include_tails=True,
    )
    if not selectors:
        return {
            **report, "status": "unavailable", "reason_code": "no_eligible_selectors",
            "reason": "No predictor cohorts met the minimum subgroup and comparison sizes.",
        }

    y = target.values

    def score(
        conditions: tuple[str, ...], features: frozenset[str], member: np.ndarray, observed: np.ndarray,
    ) -> tuple[dict[str, Any], frozenset[str], np.ndarray, np.ndarray] | None:
        support = int(member.sum())
        eligible = int(observed.sum())
        if support < minimum or eligible - support < minimum:
            return None
        mean = float(np.mean(y[member]))
        baseline = float(np.mean(y[observed]))
        lift = mean / baseline if baseline != 0.0 else None
        return ({
            "conditions": list(conditions), "support": support, "eligible_rows": eligible,
            "complement_size": eligible - support, "excluded_predictor_rows": len(y) - eligible,
            "subgroup_mean": round(mean, 6), "global_value": round(baseline, 6),
            "lift": round(lift, 3) if lift is not None else None,
            "score": abs(mean - baseline) * float(np.sqrt(support)),
        }, features, member, observed)

    def rank(candidate: tuple[dict[str, Any], frozenset[str], np.ndarray, np.ndarray]) -> tuple[float, list[str]]:
        row = candidate[0]
        return -float(row["score"]), row["conditions"]

    atomic = [
        candidate for selector in selectors
        if (candidate := score((selector.name,), frozenset({selector.feature}), selector.member, selector.observed)) is not None
    ]
    beam = sorted(atomic, key=rank)[:beam_width]
    all_found = list(beam)
    for _depth in range(2, max_depth + 1):
        combined = []
        seen: set[tuple[str, ...]] = set()
        for row, features, member, observed in beam:
            for selector in selectors:
                if selector.feature in features:
                    continue
                conditions = tuple(sorted([*row["conditions"], selector.name]))
                if conditions in seen:
                    continue
                seen.add(conditions)
                candidate = score(
                    conditions, features | {selector.feature}, member & selector.member, observed & selector.observed,
                )
                if candidate is not None:
                    combined.append(candidate)
        if not combined:
            break
        beam = sorted(combined, key=rank)[:beam_width]
        all_found.extend(beam)
    rows = [
        {**row, "score": round(row["score"], 4)}
        for row, _, _, _ in sorted(all_found, key=rank)[:beam_width * max_depth]
    ]
    return dict(to_json_safe({**report, "subgroups": rows, "global_baseline": round(float(np.mean(y)), 6)}))


def subgroup_beam_search(
    df: pd.DataFrame,
    target_col: str,
    *,
    beam_width: int = 5,
    max_depth: int = 2,
    min_support: int = 10,
    positive_category: str | int | float | bool | None = None,
) -> list[dict[str, Any]]:
    """Return the ranked rows of the subgroup beam search."""
    report = subgroup_beam_search_report(
        df, target_col, beam_width=beam_width, max_depth=max_depth, min_support=min_support,
        positive_category=positive_category,
    )
    return list(report["subgroups"])
