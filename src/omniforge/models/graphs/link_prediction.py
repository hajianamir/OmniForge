"""Full Graph Link Prediction & Graph ML Suite: 8 Topological Scorers + RRF Ensemble, Supervised Link Prediction (Edge Operators + ROC-AUC/AP), Neural GAE/VGAE Link Prediction, K-Core/Bridges & Influence Maximization."""

from __future__ import annotations

from bisect import bisect_right
from itertools import accumulate
from typing import Any

import networkx as nx
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from omniforge.core.exceptions import ModelError
from omniforge.models.deep.gnn import GraphAutoencoderLinkModel
from omniforge.models.graphs.analytics import GraphAnalyticsEngine


class _NonEdgeSampler:
    """Index the complement using adjacency lists and sample without constructing it."""

    def __init__(self, graph: nx.Graph) -> None:
        self.nodes = list(graph)
        positions = {node: i for i, node in enumerate(self.nodes)}
        self.blocked = [sorted(positions[v] for v in graph[u] if positions[v] > i) for i, u in enumerate(self.nodes)]
        self.offsets = list(accumulate(
            (len(self.nodes) - i - 1 - len(blocked) for i, blocked in enumerate(self.blocked)), initial=0
        ))
        self.size = self.offsets[-1]

    def sample(self, limit: int, rng: np.random.Generator) -> list[tuple[Any, Any]]:
        ranks = rng.choice(self.size, size=min(limit, self.size), replace=False, shuffle=False)
        pairs = []
        for rank in ranks:
            i = bisect_right(self.offsets, int(rank)) - 1
            ordinal = int(rank) - self.offsets[i]
            lo, hi = i + 1, len(self.nodes) - 1
            blocked = self.blocked[i]
            while lo < hi:
                mid = (lo + hi) // 2
                if mid - i - bisect_right(blocked, mid) <= ordinal:
                    lo = mid + 1
                else:
                    hi = mid
            pairs.append((self.nodes[i], self.nodes[lo]))
        return pairs

    def scope(self, limit: int, seed: int) -> dict[str, Any]:
        return {
            "total_non_edges": self.size, "candidate_limit": limit, "candidates_scored": min(limit, self.size),
            "sampling": "uniform_without_replacement" if self.size > limit else "exhaustive",
            "random_seed": seed, "score_basis": "ranking_score",
        }


def _edge_holdout(
    graph: nx.Graph, rng: np.random.Generator, size: int, *, chronological: bool,
) -> tuple[list[tuple[Any, Any]], list[tuple[Any, Any]], dict[str, Any]]:
    edges = list(graph.edges())
    if chronological:
        edge_times = {pair: graph.edges[pair].get("link_time") for pair in edges}
        if any(value is None for value in edge_times.values()):
            raise ModelError("Chronological link validation requires a timestamp on every edge.")
        cutoff = sorted(edge_times.values())[-size]
        train = [pair for pair in edges if edge_times[pair] < cutoff]
        test = [pair for pair in edges if edge_times[pair] >= cutoff]
        if len(train) < 2:
            raise ModelError("Chronological link validation needs earlier training edges and a later timestamp block.")
        return train, test, {"split": "chronological_first_observed_edge", "holdout_start": str(cutoff)}
    forest = {frozenset(pair) for pair in nx.minimum_spanning_edges(graph, data=False)}
    removable = [pair for pair in edges if frozenset(pair) not in forest]
    preserves_forest = len(removable) >= size
    pool = removable if preserves_forest else edges
    test = [pool[int(i)] for i in rng.choice(len(pool), size=size, replace=False)]
    test_keys = {frozenset(pair) for pair in test}
    train = [pair for pair in edges if frozenset(pair) not in test_keys]
    return train, test, {"split": "random_edge_holdout", "spanning_forest_preserved": preserves_forest}


class GraphLinkPredictionSuite(GraphAnalyticsEngine):
    """Production Graph Link Prediction & Graph ML Suite combining Topological, Supervised Embedding & Neural GAE/VGAE methods."""

    TOPOLOGICAL_METHODS: tuple[str, ...] = (
        "adamic_adar",
        "resource_allocation",
        "jaccard",
        "common_neighbors",
        "preferential_attachment",
        "katz",
        "personalized_pagerank",
        "lhn",
        "ensemble_rrf",
    )

    @staticmethod
    def _katz_matrix(undir: nx.Graph, nodes: list[Any], beta: float = 0.05, max_len: int = 4) -> np.ndarray:
        adj = np.asarray(nx.to_numpy_array(undir, nodelist=nodes, dtype=float), dtype=float)
        # Ensure strict Katz convergence: beta_eff < 1 / spectral_radius(A)
        max_deg = float(np.max(np.sum(adj, axis=1))) if adj.size > 0 else 1.0
        beta_eff = min(float(beta), 0.85 / max(max_deg, 1.0))
        acc: np.ndarray = np.zeros_like(adj)
        pwr = adj.copy()
        b = beta_eff
        for _ in range(max_len):
            acc += b * pwr
            pwr = pwr @ adj
            b *= beta_eff
        return acc

    def predict_links_advanced(
        self,
        graph: nx.Graph,
        *,
        method: str = "ensemble_rrf",
        top_k: int = 15,
        candidate_limit: int = 5000,
    ) -> list[dict[str, Any]]:
        """Score non-edges using 8 topological scorers or Reciprocal Rank Fusion (ensemble_rrf)."""
        undir = graph.to_undirected()
        nodes = list(undir.nodes())
        n = len(nodes)
        if n < 2:
            return []
        if method.lower() not in self.TOPOLOGICAL_METHODS or candidate_limit < 1 or top_k < 1:
            raise ModelError("Choose a supported ranking method and positive limits.")
        non_edges = _NonEdgeSampler(undir).sample(candidate_limit, np.random.default_rng(self.random_seed))
        if not non_edges:
            return []

        node_to_idx = {nd: i for i, nd in enumerate(nodes)}
        m = method.lower()

        def _score_single(single_m: str) -> dict[tuple[Any, Any], float]:
            if single_m == "jaccard":
                return {(u, v): float(s) for u, v, s in nx.jaccard_coefficient(undir, non_edges)}
            if single_m == "resource_allocation":
                return {(u, v): float(s) for u, v, s in nx.resource_allocation_index(undir, non_edges)}
            if single_m == "preferential_attachment":
                return {(u, v): float(s) for u, v, s in nx.preferential_attachment(undir, non_edges)}
            if single_m == "common_neighbors":
                return {(u, v): float(len(list(nx.common_neighbors(undir, u, v)))) for u, v in non_edges}
            if single_m == "lhn":
                out: dict[tuple[Any, Any], float] = {}
                for u, v in non_edges:
                    cn = len(list(nx.common_neighbors(undir, u, v)))
                    denom = max(undir.degree(u) * undir.degree(v), 1)
                    out[(u, v)] = float(cn / denom)
                return out
            if single_m == "katz":
                km = self._katz_matrix(undir, nodes)
                return {(u, v): float(km[node_to_idx[u], node_to_idx[v]]) for u, v in non_edges}
            if single_m == "personalized_pagerank":
                # Fast 2-step random-walk stationary similarity approximation for all pairs
                adj = nx.to_numpy_array(undir, nodelist=nodes, dtype=float)
                deg = adj.sum(axis=1, keepdims=True)
                P = np.divide(adj, np.where(deg > 0, deg, 1.0))
                alpha = 0.15
                ppr = alpha * (np.eye(n) + (1 - alpha) * P + ((1 - alpha) ** 2) * (P @ P) + ((1 - alpha) ** 3) * (P @ P @ P))
                sym = 0.5 * (ppr + ppr.T)
                return {(u, v): float(sym[node_to_idx[u], node_to_idx[v]]) for u, v in non_edges}
            return {(u, v): float(s) for u, v, s in nx.adamic_adar_index(undir, non_edges)}

        if m == "ensemble_rrf":
            sub_methods = ("adamic_adar", "resource_allocation", "jaccard", "katz", "personalized_pagerank")
            rrf_scores: dict[tuple[Any, Any], float] = dict.fromkeys(non_edges, 0.0)
            per_method_raw: dict[str, dict[tuple[Any, Any], float]] = {}
            for sm in sub_methods:
                smap = _score_single(sm)
                per_method_raw[sm] = smap
                ranked_pairs = sorted(smap.items(), key=lambda kv: kv[1], reverse=True)
                for rank_i, (pair, _) in enumerate(ranked_pairs, start=1):
                    rrf_scores[pair] += 1.0 / (60.0 + rank_i)
            ordered = sorted(rrf_scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
            return [
                {
                    "source": u,
                    "target": v,
                    "score": round(float(sc), 6),
                    "method": "ensemble_rrf",
                    "adamic_adar": round(float(per_method_raw["adamic_adar"].get((u, v), 0.0)), 4),
                    "jaccard": round(float(per_method_raw["jaccard"].get((u, v), 0.0)), 4),
                    "katz": round(float(per_method_raw["katz"].get((u, v), 0.0)), 5),
                }
                for (u, v), sc in ordered
            ]

        smap = _score_single(m)
        ordered = sorted(smap.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return [{"source": u, "target": v, "score": round(float(sc), 6), "method": m} for (u, v), sc in ordered]

    def topological_candidate_scope(self, graph: nx.Graph, limit: int = 5000) -> dict[str, Any]:
        return _NonEdgeSampler(graph.to_undirected()).scope(limit, self.random_seed)

    @staticmethod
    def _edge_operator(emb_u: np.ndarray, emb_v: np.ndarray, op: str) -> np.ndarray:
        if op == "l1":
            return np.asarray(np.abs(emb_u - emb_v), dtype=float)
        if op == "l2":
            return np.asarray((emb_u - emb_v) ** 2, dtype=float)
        if op == "average":
            return np.asarray(0.5 * (emb_u + emb_v), dtype=float)
        return np.asarray(emb_u * emb_v, dtype=float)  # Hadamard (Grover & Leskovec, Node2Vec 2016)

    def train_supervised_link_predictor(
        self,
        graph: nx.Graph,
        *,
        test_ratio: float = 0.2,
        edge_operator: str = "hadamard",
        classifier: str = "rf",
        embedding_dim: int = 16,
        top_k: int = 15,
        chronological: bool = False,
    ) -> dict[str, Any]:
        """Spanning-tree-safe Supervised Link Prediction with NetMF embeddings, topological pair features & ROC-AUC/AP evaluation."""
        undir = graph.to_undirected()
        edges = list(undir.edges())
        if len(edges) < 6:
            raise ModelError("Graph requires at least 6 edges for supervised train/test link prediction.")
        rng = np.random.default_rng(self.random_seed)

        if not 0 < test_ratio < 1 or edge_operator not in {"hadamard", "average", "l1", "l2"}:
            raise ModelError("Choose a supported edge operator and a test ratio between zero and one.")
        if classifier.lower() not in {"rf", "hgb", "logistic"}:
            raise ModelError("Choose a supported link classifier.")
        size = min(len(edges) - 2, max(2, int(len(edges) * test_ratio)))
        pos_train, pos_test, evaluation = _edge_holdout(undir, rng, size, chronological=chronological)
        train_g = nx.Graph()
        train_g.add_nodes_from(undir.nodes())
        train_g.add_edges_from(pos_train)

        sampler = _NonEdgeSampler(undir)
        if sampler.size < 2:
            raise ModelError("Supervised validation requires two distinct non-edges for training and holdout.")
        neg_pool = sampler.sample(min(len(edges), 10000), rng)
        rng.shuffle(neg_pool)
        split_neg = min(len(pos_train), len(neg_pool) - 1)
        neg_train = neg_pool[:split_neg]
        neg_test = neg_pool[split_neg : split_neg + len(pos_test)]

        # Compute NetMF spectral embeddings strictly on train_g (zero test-edge leakage!)
        emb_map = self.compute_node_embeddings(train_g, embedding_dim=embedding_dim)
        dim = len(next(iter(emb_map.values()))) if emb_map else 1

        def _pair_features(pairs: list[tuple[Any, Any]]) -> np.ndarray:
            rows = []
            for u, v in pairs:
                eu = emb_map.get(u, np.zeros(dim))
                ev = emb_map.get(v, np.zeros(dim))
                op_vec = self._edge_operator(eu, ev, edge_operator)
                cn = float(len(list(nx.common_neighbors(train_g, u, v))))
                du, dv = float(train_g.degree(u)), float(train_g.degree(v))
                aa = sum(1.0 / np.log(max(train_g.degree(w), 2)) for w in nx.common_neighbors(train_g, u, v))
                jac = cn / max(du + dv - cn, 1.0)
                rows.append(np.concatenate([op_vec, [cn, du * dv, aa, jac]]))
            return np.vstack(rows) if rows else np.zeros((0, dim + 4))

        X_tr = _pair_features([*pos_train, *neg_train])
        y_tr = np.array([1] * len(pos_train) + [0] * len(neg_train), dtype=int)
        X_te = _pair_features([*pos_test, *neg_test])
        y_te = np.array([1] * len(pos_test) + [0] * len(neg_test), dtype=int)

        clf_k = classifier.lower()
        if clf_k == "hgb":
            clf: Any = HistGradientBoostingClassifier(max_iter=100, random_state=self.random_seed)
        elif clf_k == "logistic":
            clf = LogisticRegression(max_iter=500, random_state=self.random_seed)
        else:
            clf = RandomForestClassifier(n_estimators=120, random_state=self.random_seed, n_jobs=-1)
        clf.fit(X_tr, y_tr)
        te_probs = clf.predict_proba(X_te)[:, 1]
        roc_auc = float(roc_auc_score(y_te, te_probs))
        ap = float(average_precision_score(y_te, te_probs))

        # Score candidate unseen non-edges on full graph by refitting classifier on full-graph embedding basis
        # (prevents SVD sign/rotation mismatch between train_g embeddings and undir embeddings)
        full_emb = self.compute_node_embeddings(undir, embedding_dim=embedding_dim)
        full_dim = len(next(iter(full_emb.values()))) if full_emb else 1

        def _full_pair_features(pairs: list[tuple[Any, Any]]) -> np.ndarray:
            rows_f = []
            for u, v in pairs:
                eu = full_emb.get(u, np.zeros(full_dim))
                ev = full_emb.get(v, np.zeros(full_dim))
                op_vec = self._edge_operator(eu, ev, edge_operator)
                cn = float(len(list(nx.common_neighbors(undir, u, v))))
                du, dv = float(undir.degree(u)), float(undir.degree(v))
                aa = sum(1.0 / np.log(max(undir.degree(w), 2)) for w in nx.common_neighbors(undir, u, v))
                jac = cn / max(du + dv - cn, 1.0)
                rows_f.append(np.concatenate([op_vec, [cn, du * dv, aa, jac]]))
            return np.vstack(rows_f) if rows_f else np.zeros((0, full_dim + 4))

        candidate_limit = 2500
        full_negative_count = min(len(edges), 10000, max(1, sampler.size - candidate_limit))
        ranking_pool = sampler.sample(candidate_limit + full_negative_count, rng)
        rng.shuffle(ranking_pool)
        neg_full, cand_edges = ranking_pool[:full_negative_count], ranking_pool[full_negative_count:]
        top_preds: list[dict[str, Any]] = []
        if cand_edges:
            X_full_tr = _full_pair_features([*edges, *neg_full])
            y_full_tr = np.array([1] * len(edges) + [0] * len(neg_full), dtype=int)
            if clf_k == "hgb":
                clf_full: Any = HistGradientBoostingClassifier(max_iter=100, random_state=self.random_seed)
            elif clf_k == "logistic":
                clf_full = LogisticRegression(max_iter=500, random_state=self.random_seed)
            else:
                clf_full = RandomForestClassifier(n_estimators=120, random_state=self.random_seed, n_jobs=-1)
            clf_full.fit(X_full_tr, y_full_tr)
            cand_probs = clf_full.predict_proba(_full_pair_features(cand_edges))[:, 1]
            order = np.argsort(cand_probs)[::-1][:top_k]
            top_preds = [
                {"source": cand_edges[int(i)][0], "target": cand_edges[int(i)][1], "score": round(float(cand_probs[int(i)]), 5), "method": f"supervised_{clf_k}_{edge_operator}"}
                for i in order
            ]

        return {
            "metrics": {
                "roc_auc": round(roc_auc, 5),
                "average_precision": round(ap, 5),
                "train_edges": len(pos_train),
                "test_edges": len(pos_test),
                "edge_operator": edge_operator,
                "classifier": clf_k,
            },
            "evaluation_scope": {
                **evaluation, "positive_train": len(pos_train), "positive_holdout": len(pos_test),
                "negative_train": len(neg_train), "negative_holdout": len(neg_test),
                "negative_sampling": "disjoint_uniform_non_edges", "basis": "sampled_edge_classification",
                "evaluation_node_scope": "all_observed_nodes",
            },
            "candidate_scope": {
                **sampler.scope(candidate_limit, self.random_seed),
                "candidates_scored": len(cand_edges), "sampling": "uniform_disjoint_from_refit_negatives",
                "refit_negative_pairs": len(neg_full),
            },
            "top_predictions": top_preds,
        }

    def predict_links_neural_gae(
        self,
        graph: nx.Graph,
        *,
        variational: bool = True,
        embedding_dim: int = 16,
        epochs: int = 60,
        top_k: int = 15,
        chronological: bool = False,
    ) -> dict[str, Any]:
        """Train Neural Graph Autoencoder (GAE/VGAE) for link prediction with held-out ROC-AUC & top predictions."""
        undir = graph.to_undirected()
        nodes = list(undir.nodes())
        n = len(nodes)
        if n < 4 or undir.number_of_edges() < 4:
            raise ModelError("Graph requires at least 4 nodes and 4 edges for Neural GAE/VGAE.")
        node_to_idx = {nd: i for i, nd in enumerate(nodes)}
        raw_edges = list(undir.edges())
        rng = np.random.default_rng(self.random_seed)
        n_test = max(1, int(len(raw_edges) * 0.2))
        pos_train_raw, pos_test_raw, evaluation = _edge_holdout(undir, rng, n_test, chronological=chronological)

        pos_test = [(node_to_idx[u], node_to_idx[v]) for u, v in pos_test_raw]
        pos_train = [(node_to_idx[u], node_to_idx[v]) for u, v in pos_train_raw]

        train_adj = np.zeros((n, n), dtype=float)
        for u, v in pos_train:
            train_adj[u, v] = 1.0
            train_adj[v, u] = 1.0
        full_adj = nx.to_numpy_array(undir, nodelist=nodes, dtype=float)
        sampler = _NonEdgeSampler(undir)
        candidate_limit = 2000
        neg_test = [(node_to_idx[u], node_to_idx[v]) for u, v in sampler.sample(min(len(pos_test), 10000), rng)]
        non_edges_idx = [(node_to_idx[u], node_to_idx[v]) for u, v in sampler.sample(candidate_limit, rng)]

        gae = GraphAutoencoderLinkModel(embedding_dim=embedding_dim, variational=variational, epochs=epochs, random_seed=self.random_seed)
        eval_metrics = gae.evaluate_link_split(train_adj, pos_test, neg_test) if neg_test else {"roc_auc": None, "average_precision": None}
        gae.fit_embeddings(full_adj)
        probs = gae.score_pairs(non_edges_idx) if non_edges_idx else np.array([])
        order = np.argsort(probs)[::-1][:top_k]
        top_preds = [
            {"source": nodes[non_edges_idx[int(i)][0]], "target": nodes[non_edges_idx[int(i)][1]], "score": round(float(probs[int(i)]), 5), "method": "neural_vgae" if variational else "neural_gae"}
            for i in order
        ]
        return {
            "metrics": eval_metrics, "top_predictions": top_preds,
            "evaluation_scope": {
                **evaluation, "positive_train": len(pos_train), "positive_holdout": len(pos_test),
                "negative_holdout": len(neg_test), "negative_sampling": "uniform_non_edges",
                "basis": "sampled_edge_classification", "evaluation_node_scope": "all_observed_nodes",
                "status": "available" if neg_test else "unavailable",
                "reason": None if neg_test else "The graph contains no non-edges.",
            },
            "candidate_scope": sampler.scope(candidate_limit, self.random_seed),
        }

    @staticmethod
    def analyze_structure_and_influence(graph: nx.Graph, *, top_influencers: int = 5) -> dict[str, Any]:
        """Compute K-Core decomposition, Bridges, Articulation Points, Connected Components & Top Influential Seed Nodes."""
        undir = graph.to_undirected()
        undir.remove_edges_from(nx.selfloop_edges(undir))
        core_num = nx.core_number(undir) if undir.number_of_nodes() > 0 else {}
        bridges = [(str(u), str(v)) for u, v in list(nx.bridges(undir))[:50]]
        art_pts = [str(n) for n in list(nx.articulation_points(undir))[:50]]
        pr = nx.pagerank(undir) if undir.number_of_nodes() > 0 else {}
        # Greedy degree-discount seed selection for influence maximization
        deg_rem = {n: undir.degree(n) for n in undir.nodes()}
        selected_seeds: list[dict[str, Any]] = []
        chosen: set[Any] = set()
        for rank in range(1, min(top_influencers, undir.number_of_nodes()) + 1):
            cands = [(n, deg_rem[n] + 10.0 * pr.get(n, 0.0)) for n in undir.nodes() if n not in chosen]
            if not cands:
                break
            best_n, best_sc = max(cands, key=lambda kv: kv[1])
            chosen.add(best_n)
            for nb in undir.neighbors(best_n):
                if nb in deg_rem:
                    deg_rem[nb] = max(0, deg_rem[nb] - 1)
            selected_seeds.append({"rank": rank, "node": str(best_n), "degree": int(undir.degree(best_n)), "pagerank": round(float(pr.get(best_n, 0.0)), 5), "k_core": int(core_num.get(best_n, 0)), "influence_score": round(float(best_sc), 4)})
        return {
            "n_nodes": undir.number_of_nodes(),
            "n_edges": undir.number_of_edges(),
            "density": round(float(nx.density(undir)), 6),
            "n_components": nx.number_connected_components(undir),
            "max_k_core": max(core_num.values()) if core_num else 0,
            "n_bridges": len(bridges),
            "bridges": bridges[:20],
            "articulation_points": art_pts[:20],
            "top_influencers": selected_seeds,
        }
