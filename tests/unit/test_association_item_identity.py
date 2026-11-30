"""Association identities must survive display-label collisions and missing values."""

from __future__ import annotations

import pandas as pd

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
        assert 0 < row["p_value"] <= row["fdr_q_value"] < 1e-8
        assert row["lift"] == 60 / count
        assert row["antecedent_items"] == [{"column": "zone", "value": f"id={level}"}]
    null_label = [s for s in result["frequent_itemsets"] if s["items"] == [{"column": "zone=id", "value": "<NA>"}]]
    assert len(null_label) == 1 and null_label[0]["count"] == 10
