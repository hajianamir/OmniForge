"""Candidate sampling and reconstruction holdout regression checks."""

import networkx as nx
import numpy as np

from omniforge.models.deep.gnn import GraphAutoencoderLinkModel
from omniforge.models.graphs.link_prediction import GraphLinkPredictionSuite, _NonEdgeSampler


def test_bounded_candidate_sampler_matches_dense_complement_and_repeats(monkeypatch):
    graph = nx.gnm_random_graph(36, 620, seed=7)
    expected = {frozenset(pair) for pair in nx.non_edges(graph)}
    monkeypatch.setattr(nx, "non_edges", lambda *_: (_ for _ in ()).throw(AssertionError("non-edge enumeration")))
    sampler = _NonEdgeSampler(graph)
    assert {frozenset(pair) for pair in sampler.sample(100, np.random.default_rng(42))} == expected

    sparse = nx.path_graph(180)
    suite = GraphLinkPredictionSuite()
    first = suite.predict_links_advanced(sparse, method="jaccard", top_k=10, candidate_limit=25)
    assert first == suite.predict_links_advanced(sparse, method="jaccard", top_k=10, candidate_limit=25)
    assert suite.topological_candidate_scope(sparse, limit=25)["candidates_scored"] == 25
    assert all(not sparse.has_edge(row["source"], row["target"]) for row in first)


def test_neural_split_masks_both_holdout_classes_and_leaves_empty_metrics(monkeypatch):
    model = GraphAutoencoderLinkModel()
    excluded = []

    def fit(_adj, *, features, excluded_pairs):
        excluded.extend(excluded_pairs)

    monkeypatch.setattr(model, "fit_embeddings", fit)
    monkeypatch.setattr(model, "score_pairs", lambda _: np.array([0.7, 0.3]))
    adjacency = np.zeros((4, 4))
    assert model.evaluate_link_split(adjacency, [(0, 1)], [(1, 2)])["roc_auc"] == 1
    assert excluded == [(0, 1), (1, 2)]
    assert model.evaluate_link_split(adjacency, [(0, 1)], []) == {"roc_auc": None, "average_precision": None}
