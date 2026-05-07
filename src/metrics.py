"""Graph-level and node-level network metrics."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd


def giant_component(G: nx.Graph) -> nx.Graph:
    """Return the largest connected component as a subgraph."""
    if G.number_of_nodes() == 0:
        return G
    largest_cc = max(nx.connected_components(G), key=len)
    return G.subgraph(largest_cc).copy()


def safe_average_shortest_path(G: nx.Graph) -> float:
    """Average shortest path length on the giant component.

    Returns NaN if the graph has fewer than 2 nodes.
    """
    gc = giant_component(G)
    if gc.number_of_nodes() < 2:
        return np.nan
    return nx.average_shortest_path_length(gc)


def compute_global_metrics(G: nx.Graph) -> dict:
    """Compute a dictionary of global network metrics."""
    n = G.number_of_nodes()
    m = G.number_of_edges()
    gc = giant_component(G)

    metrics = {
        "n_nodes": n,
        "n_edges": m,
        "density": nx.density(G),
        "avg_degree": (2 * m / n) if n > 0 else 0,
        "clustering_coefficient": nx.average_clustering(G, weight="weight"),
        "n_components": nx.number_connected_components(G),
        "giant_component_size": gc.number_of_nodes(),
        "giant_component_fraction": gc.number_of_nodes() / n if n > 0 else 0,
        "avg_shortest_path": safe_average_shortest_path(G),
        "transitivity": nx.transitivity(G),
    }
    return metrics


def compute_centrality_metrics(G: nx.Graph) -> pd.DataFrame:
    """Compute node-level centrality metrics.

    Returns a DataFrame with columns: ticker, degree, weighted_degree,
    eigenvector, betweenness, closeness.
    """
    degree = dict(G.degree())
    weighted_degree = dict(G.degree(weight="weight"))

    try:
        eigenvector = nx.eigenvector_centrality_numpy(G, weight="weight")
    except Exception:
        eigenvector = {n: np.nan for n in G.nodes()}

    betweenness = nx.betweenness_centrality(G, weight="weight")
    closeness = nx.closeness_centrality(G)

    df = pd.DataFrame({
        "ticker": list(G.nodes()),
        "degree": [degree[n] for n in G.nodes()],
        "weighted_degree": [weighted_degree[n] for n in G.nodes()],
        "eigenvector": [eigenvector.get(n, np.nan) for n in G.nodes()],
        "betweenness": [betweenness[n] for n in G.nodes()],
        "closeness": [closeness[n] for n in G.nodes()],
    })
    return df.sort_values("eigenvector", ascending=False).reset_index(drop=True)


def compute_assortativity(G: nx.Graph, attribute: str) -> float:
    """Compute assortativity coefficient for a categorical node attribute."""
    try:
        return nx.attribute_assortativity_coefficient(G, attribute)
    except Exception:
        return np.nan


def compute_weighted_degree(G: nx.Graph) -> dict[str, float]:
    """Return weighted degree (strength) for every node."""
    return dict(G.degree(weight="weight"))


def degree_centralization(G: nx.Graph) -> float:
    """Freeman degree centralization index."""
    if G.number_of_nodes() < 3:
        return np.nan
    deg = dict(nx.degree_centrality(G))
    max_c = max(deg.values())
    n = G.number_of_nodes()
    numerator = sum(max_c - c for c in deg.values())
    denominator = (n - 1) * (n - 2) / (n - 1)  # max possible for star graph
    return numerator / denominator if denominator > 0 else np.nan
