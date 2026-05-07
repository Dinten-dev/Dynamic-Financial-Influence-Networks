"""Network robustness: random and targeted node removal simulations."""

from __future__ import annotations

import random

import networkx as nx
import numpy as np
import pandas as pd


def _giant_component_fraction(G: nx.Graph) -> float:
    """Fraction of nodes in the largest connected component."""
    if G.number_of_nodes() == 0:
        return 0.0
    return max(len(c) for c in nx.connected_components(G)) / G.number_of_nodes()


def simulate_random_removal(
    G: nx.Graph,
    steps: int | None = None,
    seed: int = 42,
    n_runs: int = 10,
) -> pd.DataFrame:
    """Simulate random node removal and track giant component size.

    Averages over *n_runs* random orderings for stability.
    """
    n = G.number_of_nodes()
    if steps is None:
        steps = n
    steps = min(steps, n)

    rng = random.Random(seed)
    all_curves: list[list[float]] = []

    for _ in range(n_runs):
        H = G.copy()
        nodes = list(H.nodes())
        rng.shuffle(nodes)
        curve = [_giant_component_fraction(H)]
        for i in range(steps):
            H.remove_node(nodes[i])
            curve.append(_giant_component_fraction(H))
        all_curves.append(curve)

    avg_curve = np.mean(all_curves, axis=0)
    return pd.DataFrame({
        "nodes_removed": list(range(steps + 1)),
        "fraction_removed": [i / n for i in range(steps + 1)],
        "giant_component_fraction": avg_curve,
        "strategy": "random",
    })


def simulate_targeted_removal(
    G: nx.Graph,
    centrality_func: str = "degree",
    steps: int | None = None,
) -> pd.DataFrame:
    """Simulate targeted node removal by recalculating centrality each step."""
    n = G.number_of_nodes()
    if steps is None:
        steps = n
    steps = min(steps, n)

    H = G.copy()
    curve = [_giant_component_fraction(H)]

    centrality_funcs = {
        "degree": lambda g: dict(g.degree()),
        "betweenness": lambda g: nx.betweenness_centrality(g),
    }
    if centrality_func not in centrality_funcs:
        raise ValueError(f"Unknown centrality: {centrality_func}")
    calc = centrality_funcs[centrality_func]

    for _ in range(steps):
        if H.number_of_nodes() == 0:
            curve.append(0.0)
            continue
        cent = calc(H)
        target = max(cent, key=cent.get)
        H.remove_node(target)
        curve.append(_giant_component_fraction(H))

    return pd.DataFrame({
        "nodes_removed": list(range(steps + 1)),
        "fraction_removed": [i / n for i in range(steps + 1)],
        "giant_component_fraction": curve,
        "strategy": f"targeted_{centrality_func}",
    })


def compute_giant_component_curve(
    G: nx.Graph,
    steps: int | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Run both random and targeted removal and combine results."""
    random_df = simulate_random_removal(G, steps=steps, seed=seed)
    degree_df = simulate_targeted_removal(G, "degree", steps=steps)
    betweenness_df = simulate_targeted_removal(G, "betweenness", steps=steps)
    return pd.concat([random_df, degree_df, betweenness_df], ignore_index=True)
