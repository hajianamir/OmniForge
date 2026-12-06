"""Direct sklearn prequential comparator and independent active-query scores."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from sklearn.linear_model import SGDClassifier, SGDRegressor

from omniforge.core.exceptions import DataValidationError
from omniforge.mlops import ActiveLabelingSession, IncrementalEstimator
from omniforge.mlops.incremental import IncrementalTask


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_prequential_batches_match_explicit_score_then_partial_fit(task: IncrementalTask) -> None:
    rng = np.random.default_rng(814)
    x = rng.normal(size=(80, 3))
    y = rng.integers(0, 3, size=80) if task == "classification" else x @ [1, 2, -3] + rng.normal(scale=0.2, size=80)
    engine = IncrementalEstimator(
        task=task, n_features=3, n_classes=3 if task == "classification" else None, random_seed=12
    )
    ref = (
        SGDClassifier(loss="log_loss", random_state=12, shuffle=False)
        if task == "classification"
        else SGDRegressor(
            loss="squared_error",
            random_state=12,
            shuffle=False,
        )
    )
    losses = []
    hits = []
    start = 0
    for sequence, end in enumerate((8, 17, 20, 41, 70, 80), 1):
        batch_x, batch_y = x[start:end], y[start:end]
        receipt = engine.update(batch_x, batch_y, row_ids=[f"row{i}" for i in range(start, end)], sequence=sequence)
        if sequence == 1:
            assert receipt.mean_loss is None and receipt.predictions is None
        else:
            pred = ref.predict(batch_x)
            np.testing.assert_allclose(receipt.predictions, pred)
            if isinstance(ref, SGDClassifier):
                p = ref.predict_proba(batch_x)
                values = [-math.log(max(p[i, int(label)], np.finfo(float).tiny)) for i, label in enumerate(batch_y)]
                hits.extend(pred == batch_y)
                assert receipt.snapshot.accuracy == pytest.approx(np.mean(hits))
            else:
                values = (pred - batch_y) ** 2
            losses.extend(values)
            assert receipt.mean_loss == pytest.approx(np.mean(values))
            assert receipt.snapshot.mean_loss == pytest.approx(np.mean(losses))
        if isinstance(ref, SGDClassifier):
            ref.partial_fit(batch_x, batch_y, classes=np.arange(3))
        else:
            ref.partial_fit(batch_x, batch_y)
        np.testing.assert_allclose(engine.predict(x[:3]), ref.predict(x[:3]))
        assert receipt.snapshot.trained_rows == end
        assert receipt.snapshot.scored_rows == end - 8
        start = end


def test_prequential_rejections_do_not_change_state_or_predictions() -> None:
    model = IncrementalEstimator(task="regression", n_features=1, reserved_ids=["test"], max_rows=3)
    with pytest.raises(DataValidationError, match="initial"):
        model.predict([[0.0]])
    model.update([[0.0], [1.0]], [0.0, 4.0], row_ids=["0", "1"], sequence=1)
    state = model.snapshot()
    predictions = model.predict([[0.0], [1.0]])
    for values, y, ids, seq in [
        ([[0.0]], [1.0], ["1"], 2),
        ([[0.0]], [1.0], ["test"], 2),
        ([[0.0]], [1.0], ["2"], 3),
        ([[0.0], [1.0]], [1.0, 2.0], ["2", "3"], 2),
        ([[1.0]], [1e300], ["2"], 2),
    ]:
        with pytest.raises(DataValidationError):
            model.update(values, y, row_ids=ids, sequence=seq)
        assert model.snapshot() == state
        np.testing.assert_array_equal(model.predict([[0.0], [1.0]]), predictions)
    model.update([[0.0]], [1.0], row_ids=["2"], sequence=2)
    assert model.snapshot().trained_rows == 3


def test_backend_failure_in_training_is_atomic() -> None:
    model = IncrementalEstimator(task="regression", n_features=1)
    with pytest.raises(DataValidationError, match="partial_fit"):
        model.update([[1e308]], [1e308], row_ids=["row"], sequence=1)
    assert model.snapshot().batches == 0
    assert model.update([[1.0]], [1.0], row_ids=["row"], sequence=1).snapshot.batches == 1


@pytest.mark.parametrize("policy", ["entropy", "margin", "random"])
def test_active_selection_matches_independent_ranking_and_replays(policy) -> None:
    features = np.random.default_rng(27).normal(size=(30, 2))
    ids = [f"{i:02}" for i in range(29, -1, -1)]
    model = ActiveLabelingSession(
        features, row_ids=ids, n_classes=3, budget=7, random_seed=73, holdout_ids=["05", "18"]
    )
    reverse = ActiveLabelingSession(
        features[::-1], row_ids=ids[::-1], n_classes=3, budget=7, random_seed=73, holdout_ids=["18", "05"]
    )
    seeds = {"00": 0, "04": 1, "16": 2, "07": 1}
    model.seed(seeds)
    reverse.seed(dict(reversed(list(seeds.items()))))
    candidates = sorted(set(ids) - seeds.keys() - {"05", "18"})
    probabilities = model.predict_proba(features[[ids.index(i) for i in candidates]])
    if policy == "entropy":
        scores = [-sum(p * math.log(p) for p in P if p > 0) for P in probabilities]
    elif policy == "margin":
        scores = [1 + sorted(P)[-2] - max(P) for P in probabilities]
    else:
        scores = np.random.Generator(np.random.PCG64(np.random.SeedSequence([73, 1]))).random(len(candidates))
    expected = sorted(zip(candidates, scores, strict=True), key=lambda p: (-p[1], p[0]))[:4]
    query = model.query(4, policy=policy)
    assert query == reverse.query(4, policy=policy)
    assert query.row_ids == tuple(i for i, _ in expected)
    assert query.priorities == pytest.approx([s for _, s in expected])
    labels = {i: int(i) % 3 for i in query.row_ids}
    receipt = model.submit(query, labels)
    assert receipt == reverse.submit(query, labels)
    assert model.query(3) == reverse.query(3)
    assert model.remaining_budget == 0 and model.history == (query,)
    assert not set(query.row_ids) & set(model.pending.row_ids)


def test_active_labels_never_train_holdout_unknown_or_duplicate_rows() -> None:
    model = ActiveLabelingSession(
        [[1.0], [1.0], [1.0], [1.0], [1.0], [1.0]],
        row_ids=["d", "a", "b", "c", "e", "holdout"],
        budget=2,
        n_classes=2,
        holdout_ids=["holdout"],
    )
    with pytest.raises(DataValidationError, match="Seed"):
        model.query(1)
    with pytest.raises(DataValidationError, match="held-out"):
        model.seed({"a": 0, "holdout": 1})
    model.seed({"a": 0, "b": 1})
    query = model.query(2, policy="margin")
    assert query.row_ids == ("c", "d")  # Identical features resolve by stable IDs.
    original = model.snapshot()
    for q, labels in [
        (query, {"holdout": 1, "d": 0}),
        (query, {"c": 1}),
        (query, {"c": 2, "d": 1}),
        (replace(query, model_revision=99), {"c": 0, "d": 1}),
    ]:
        with pytest.raises(DataValidationError):
            model.submit(q, labels)
        assert model.snapshot() == original
        assert model.pending == query
    model.submit(query, {"c": 0, "d": 1})
    with pytest.raises(DataValidationError, match="pending"):
        model.submit(query, {"c": 0, "d": 1})
    with pytest.raises(DataValidationError, match="Query count"):
        model.query(1)
