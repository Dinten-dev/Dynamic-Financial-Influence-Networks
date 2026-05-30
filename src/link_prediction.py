"""Link prediction (LE8): can structural heuristics anticipate which new
stock-pairs will start co-moving in the next period?

The experiment trains on the co-movement network as it looks in one window
(``G_train``) and evaluates how well classic neighborhood-based predictors
rank the non-edges of that window by their probability of *becoming* edges in
the following window (``G_target``).
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# NetworkX built-in predictors. Each takes (G, ebunch) and yields (u, v, score).
PREDICTORS = {
    "Jaccard Coefficient": nx.jaccard_coefficient,
    "Adamic-Adar": nx.adamic_adar_index,
    "Resource Allocation": nx.resource_allocation_index,
    "Preferential Attachment": nx.preferential_attachment,
}


def align_graphs(G_train: nx.Graph, G_target: nx.Graph) -> tuple[nx.Graph, nx.Graph]:
    """Restrict both graphs to the nodes they share, so labels are well defined."""
    common = sorted(set(G_train.nodes()) & set(G_target.nodes()))
    return G_train.subgraph(common).copy(), G_target.subgraph(common).copy()


def _candidate_labels(
    G_train: nx.Graph, G_target: nx.Graph
) -> tuple[list[tuple[str, str]], np.ndarray]:
    """Non-edges of the train graph, labeled 1 if they appear in the target graph."""
    candidates = list(nx.non_edges(G_train))
    target_edges = {frozenset(e) for e in G_target.edges()}
    labels = np.array(
        [1 if frozenset((u, v)) in target_edges else 0 for u, v in candidates],
        dtype=int,
    )
    return candidates, labels


def _scores_for(
    predictor, G_train: nx.Graph, candidates: list[tuple[str, str]]
) -> np.ndarray:
    """Score every candidate non-edge with a single predictor."""
    raw = {frozenset((u, v)): float(s) for u, v, s in predictor(G_train, candidates)}
    return np.array([raw.get(frozenset((u, v)), 0.0) for u, v in candidates])


def precision_at_k(labels: np.ndarray, scores: np.ndarray, k: int) -> float:
    """Fraction of the top-k highest-scored candidates that really formed."""
    if k <= 0 or len(scores) == 0:
        return float("nan")
    k = min(k, len(scores))
    top = np.argsort(-scores)[:k]
    return float(labels[top].mean())


def evaluate_predictors(
    G_train: nx.Graph,
    G_target: nx.Graph,
    k: int = 50,
) -> tuple[pd.DataFrame, dict]:
    """Run every predictor and score it with ROC-AUC and precision@k.

    Returns
    -------
    scores_df : DataFrame
        One row per predictor with columns ``predictor``, ``roc_auc``,
        ``precision_at_k``, plus the shared experiment context.
    context : dict
        Bookkeeping (node counts, candidate counts, number of new edges).
    """
    G_train, G_target = align_graphs(G_train, G_target)
    candidates, labels = _candidate_labels(G_train, G_target)

    n_pos = int(labels.sum())
    context = {
        "n_nodes": G_train.number_of_nodes(),
        "train_edges": G_train.number_of_edges(),
        "target_edges": G_target.number_of_edges(),
        "n_candidates": len(candidates),
        "new_edges": n_pos,
    }

    rows = []
    can_auc = 0 < n_pos < len(labels)
    for name, fn in PREDICTORS.items():
        scores = _scores_for(fn, G_train, candidates)
        rows.append(
            {
                "predictor": name,
                "roc_auc": float(roc_auc_score(labels, scores)) if can_auc else np.nan,
                "precision_at_k": precision_at_k(labels, scores, k),
                "k": k,
                "n_candidates": len(candidates),
                "new_edges": n_pos,
            }
        )

    # Random baseline: scoring at chance gives AUC = 0.5 and base-rate precision.
    base_rate = n_pos / len(labels) if len(labels) else np.nan
    rows.append(
        {
            "predictor": "Random Baseline",
            "roc_auc": 0.5 if can_auc else np.nan,
            "precision_at_k": base_rate,
            "k": k,
            "n_candidates": len(candidates),
            "new_edges": n_pos,
        }
    )

    scores_df = pd.DataFrame(rows).sort_values("roc_auc", ascending=False, na_position="last")
    return scores_df.reset_index(drop=True), context


def top_predicted_links(
    G_train: nx.Graph,
    G_target: nx.Graph,
    predictor_name: str = "Adamic-Adar",
    k: int = 15,
) -> pd.DataFrame:
    """Top-k predicted new links from one predictor, flagged with whether they formed."""
    G_train, G_target = align_graphs(G_train, G_target)
    candidates, labels = _candidate_labels(G_train, G_target)
    scores = _scores_for(PREDICTORS[predictor_name], G_train, candidates)

    order = np.argsort(-scores)[:k]
    target_edges = {frozenset(e) for e in G_target.edges()}
    rows = []
    for idx in order:
        u, v = candidates[idx]
        rows.append(
            {
                "stock_a": u,
                "stock_b": v,
                "score": float(scores[idx]),
                "did_form": frozenset((u, v)) in target_edges,
            }
        )
    return pd.DataFrame(rows)
