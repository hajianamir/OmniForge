"""Association identities must survive display-label collisions and missing values."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import hypergeom

from omniforge.models.mining.miner import AssociationRuleMiner


def test_rule_identity_preserves_common_prefixes_delimiters_and_missingness() -> None:
    prefix = "shared-category-prefix-of-24-characters"
    a, b = f"{prefix}-north", f"{prefix}-south"
    frame = pd.DataFrame({
        "zone": [f"id={a}"] * 30 + [f"id={b}"] * 20 + [None] * 10,
        "zone=id": [a] * 30 + [b] * 20 + ["<NA>"] * 10,
    })
    result = AssociationRuleMiner().mine(frame, min_support=0.1, min_confidence=1, min_lift=1)
    assert result["n_items_evaluated"] == 5
    rules = {
        (row["antecedent_items"][0]["value"], row["consequent_item"]["value"]): row
        for row in result["rules"] if row["consequent_item"]["column"] == "zone=id"
    }
    assert set(rules) == {(f"id={a}", a), (f"id={b}", b)}
    for level, count in [(a, 30), (b, 20)]:
        row = rules[f"id={level}", level]
        assert row["count"] == count
        assert row["support"] == round(count / 60, 4)
        assert row["confidence"] == 1
        assert row["conviction"] is None and row["conviction_status"] == "infinite"
        assert row["p_value"] is None and row["significant"] is None
        assert row["lift"] == 60 / count
        assert row["antecedent_items"] == [{"column": "zone", "value": f"id={level}"}]
    null_label = [s for s in result["frequent_itemsets"] if s["items"] == [{"column": "zone=id", "value": "<NA>"}]]
    assert len(null_label) == 1 and null_label[0]["count"] == 10


def test_confirmation_keeps_discovery_quantiles_and_unavailable_candidates_in_holm_family() -> None:
    discovery = pd.DataFrame({
        "x": np.arange(30),
        "group": ["low"] * 10 + ["mid"] * 10 + ["high"] * 10,
        "unavailable": ["low"] * 10 + ["mid"] * 10 + ["high"] * 10,
    })
    validation = pd.DataFrame({
        "x": [2] * 12 + [8] * 12 + [20] * 6 + [60] * 6,
        "group": ["low"] * 24 + ["high"] * 12,
    })
    result = AssociationRuleMiner().mine(discovery, validation_df=validation)
    rules = result["rules"]
    low = next(row for row in rules if row["antecedent"] == "x=Low" and row["consequent"] == "group=low")
    expected = hypergeom.sf(23, 36, 24, 24)
    assert low["p_value"] == pytest.approx(expected)
    assert low["significant"] is True
    assert low["validation_rows"] == 36
    assert low["correction_family_size"] == len(rules)
    assert low["holm_adjusted_p_value"] == pytest.approx(expected * len(rules))
    unavailable = [row for row in rules if "unavailable=" in row["rule"]]
    assert unavailable
    assert all(
        row["inference_status"] == "validation_unavailable" and row["significant"] is None
        for row in unavailable
    )
