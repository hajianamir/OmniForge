"""Validation draws must remain in the uint32 seed domain at the upper boundary."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from omniforge.data.splitting import LeakageSafeSplitter, SplitConfig, SplitStrategyType


@pytest.mark.parametrize("strategy", ["random", "stratified", "group"])
def test_maximum_uint32_uses_zero_for_validation_without_changing_holdout(strategy: SplitStrategyType) -> None:
    positions = np.arange(80)
    groups = (positions // 4).astype(str)
    labels = positions % 2
    frame = pd.DataFrame({"x": positions, "group": groups, "label": labels})
    seed = 2**32 - 1
    result = LeakageSafeSplitter(SplitConfig(
        strategy=strategy, test_size=0.2, val_size=0.2,
        random_seed=seed, group_col="group" if strategy == "group" else None,
    )).split(frame, target_col="label")
    if strategy == "group":
        development, holdout = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed).split(positions, groups=groups))
        train, validation = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=0).split(
            development, groups=groups[development],
        ))
        train, validation = development[train], development[validation]
    else:
        stratify = labels if strategy == "stratified" else None
        development, holdout = train_test_split(positions, test_size=0.2, random_state=seed, stratify=stratify)
        train, validation = train_test_split(
            development, test_size=0.25, random_state=0,
            stratify=None if stratify is None else stratify[development],
        )
    np.testing.assert_array_equal(result.test_indices, holdout)
    np.testing.assert_array_equal(result.val_indices, validation)
    np.testing.assert_array_equal(result.train_indices, train)
    assert result.audit_report is not None and result.audit_report.passed
