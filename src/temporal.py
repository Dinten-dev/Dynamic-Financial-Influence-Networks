"""Temporal network analysis: rolling windows, edge stability, centrality drift."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd


def rolling_windows(
    returns: pd.DataFrame,
    window: int,
    step: int,
) -> list[tuple[pd.Timestamp, pd.Timestamp, pd.DataFrame]]:
    """Yield (start_date, end_date, sub_returns) for each rolling window."""
    results = []
    for start in range(0, len(returns) - window + 1, step):
        end = start + window
        sub = returns.iloc[start:end]
        results.append((sub.index[0], sub.index[-1], sub))
    return results


def edge_jaccard_similarity(G1: nx.Graph, G2: nx.Graph) -> float:
    """Jaccard similarity between two edge sets."""
    e1 = set(G1.edges())
    e2 = set(G2.edges())
    # Also consider reversed edges for undirected graphs
    e1_sym = e1 | {(b, a) for a, b in e1}
    e2_sym = e2 | {(b, a) for a, b in e2}
    intersection = e1_sym & e2_sym
    union = e1_sym | e2_sym
    if not union:
        return 1.0
    return len(intersection) / len(union)


def centrality_drift(
    centrality_series: list[tuple[str, pd.Series]],
    top_n: int = 20,
) -> pd.DataFrame:
    """Measure how much the top-N central nodes change over time.

    Parameters
    ----------
    centrality_series : list of (date_label, Series)
        Each Series maps ticker → centrality value.
    top_n : int
        Number of top nodes to track.

    Returns a DataFrame with columns: window, jaccard_top_n, rank_corr.
    """
    records = []
    for i in range(1, len(centrality_series)):
        label_prev, c_prev = centrality_series[i - 1]
        label_curr, c_curr = centrality_series[i]

        top_prev = set(c_prev.nlargest(top_n).index)
        top_curr = set(c_curr.nlargest(top_n).index)
        jaccard = len(top_prev & top_curr) / len(top_prev | top_curr) if (top_prev | top_curr) else 1.0

        # Spearman rank correlation on common nodes
        common = sorted(set(c_prev.index) & set(c_curr.index))
        if len(common) > 5:
            from scipy.stats import spearmanr
            rho, _ = spearmanr(c_prev.reindex(common), c_curr.reindex(common))
        else:
            rho = np.nan

        records.append({
            "window": label_curr,
            "jaccard_top_n": jaccard,
            "rank_correlation": rho,
        })
    return pd.DataFrame(records)


def temporal_metric_table(
    metrics_over_time: list[tuple[str, str, dict]],
) -> pd.DataFrame:
    """Convert a list of (start, end, metrics_dict) into a tidy DataFrame."""
    records = []
    for start, end, m in metrics_over_time:
        row = {"window_start": start, "window_end": end}
        row.update(m)
        records.append(row)
    return pd.DataFrame(records)
