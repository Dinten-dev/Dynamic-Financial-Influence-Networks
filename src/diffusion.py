"""Diffusion / shock propagation (LE9): if a few stocks get hit, how far does
the shock travel through the co-movement network?

We run two textbook diffusion models on the correlation network:

* **Independent Cascade** - every freshly activated stock gets one chance to
  activate each still-inactive neighbour with a fixed probability.
* **Threshold** - a stock flips once a large enough fraction of its neighbours
  is already active.

Both are driven from a set of seed stocks, chosen either as the most central
hubs or at random, so we can compare seeding strategies.

``ndlib`` is used when available; a small manual Independent Cascade is kept as
a fallback so the notebook never hard-crashes if the import fails.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

try:  # pragma: no cover - exercised at import time
    import ndlib.models.ModelConfig as mc
    from ndlib.models.epidemics import IndependentCascadesModel, ThresholdModel

    _HAVE_NDLIB = True
except Exception:  # pragma: no cover
    _HAVE_NDLIB = False


def select_seeds(
    G: nx.Graph,
    k: int,
    strategy: str = "central",
    seed: int = 42,
) -> list:
    """Pick ``k`` seed nodes by degree centrality (``central``) or at random."""
    if strategy == "central":
        ranked = sorted(G.degree(), key=lambda x: x[1], reverse=True)
        return [n for n, _ in ranked[:k]]
    if strategy == "random":
        rng = np.random.default_rng(seed)
        nodes = list(G.nodes())
        return list(rng.choice(nodes, size=min(k, len(nodes)), replace=False))
    raise ValueError(f"Unknown seed strategy: {strategy}")


def _manual_independent_cascade(
    G: nx.Graph, seeds, edge_prob: float, steps: int, rng: np.random.Generator
) -> list[int]:
    """Fallback Independent Cascade. Returns cumulative #activated per iteration."""
    infected = set(seeds)
    newly = set(seeds)
    cumulative = [len(infected)]
    for _ in range(steps):
        nxt = set()
        for u in newly:
            for v in G.neighbors(u):
                if v not in infected and rng.random() < edge_prob:
                    nxt.add(v)
        infected |= nxt
        newly = nxt
        cumulative.append(len(infected))
        if not newly:
            break
    while len(cumulative) < steps + 1:  # pad once spreading stops
        cumulative.append(cumulative[-1])
    return cumulative


def _ndlib_curve(model, steps: int, active_statuses: tuple[int, ...]) -> list[int]:
    """Run an ndlib model and return cumulative #activated per iteration."""
    iterations = model.iteration_bunch(steps + 1)
    curve = []
    for it in iterations:
        counts = it["node_count"]
        curve.append(int(sum(counts.get(s, 0) for s in active_statuses)))
    return curve


def simulate_diffusion(
    G: nx.Graph,
    seeds,
    model: str = "independent_cascade",
    edge_prob: float = 0.05,
    node_threshold: float = 0.30,
    steps: int = 15,
    n_runs: int = 30,
    seed: int = 42,
) -> np.ndarray:
    """Average cumulative reach (as a fraction of all nodes) per iteration.

    Returns an array of length ``steps + 1``.
    """
    n = G.number_of_nodes()
    curves = []
    for run in range(n_runs):
        rng = np.random.default_rng(seed + run)
        if model == "independent_cascade":
            if _HAVE_NDLIB:
                m = IndependentCascadesModel(G, seed=seed + run)
                cfg = mc.Configuration()
                cfg.add_model_initial_configuration("Infected", list(seeds))
                for e in G.edges():
                    cfg.add_edge_configuration("threshold", e, edge_prob)
                m.set_initial_status(cfg)
                # statuses: 1 = Infected (active this step), 2 = Removed (was active)
                curve = _ndlib_curve(m, steps, active_statuses=(1, 2))
            else:
                curve = _manual_independent_cascade(G, seeds, edge_prob, steps, rng)
        elif model == "threshold":
            if not _HAVE_NDLIB:
                raise RuntimeError("ndlib is required for the threshold model.")
            m = ThresholdModel(G, seed=seed + run)
            cfg = mc.Configuration()
            cfg.add_model_initial_configuration("Infected", list(seeds))
            for node in G.nodes():
                cfg.add_node_configuration("threshold", node, node_threshold)
            m.set_initial_status(cfg)
            curve = _ndlib_curve(m, steps, active_statuses=(1,))
        else:
            raise ValueError(f"Unknown model: {model}")

        # pad/trim to a fixed length
        curve = curve[: steps + 1]
        while len(curve) < steps + 1:
            curve.append(curve[-1])
        curves.append(curve)

    return np.array(curves, dtype=float).mean(axis=0) / max(n, 1)


def diffusion_experiment(
    G: nx.Graph,
    k_seeds: int = 5,
    edge_prob: float = 0.05,
    node_threshold: float = 0.30,
    steps: int = 15,
    n_runs: int = 30,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict]:
    """Run IC and Threshold models for central vs random seeds.

    Returns a tidy DataFrame (model, seed_strategy, iteration, reach_fraction)
    and a context dict with seed names and final reach values.
    """
    central_seeds = select_seeds(G, k_seeds, "central", seed)
    random_seeds = select_seeds(G, k_seeds, "random", seed)

    records = []
    finals = {}
    combos = [
        ("Independent Cascade", "independent_cascade", "Central seeds", central_seeds),
        ("Independent Cascade", "independent_cascade", "Random seeds", random_seeds),
        ("Threshold", "threshold", "Central seeds", central_seeds),
        ("Threshold", "threshold", "Random seeds", random_seeds),
    ]
    for model_label, model_key, strat_label, seeds in combos:
        curve = simulate_diffusion(
            G, seeds, model=model_key,
            edge_prob=edge_prob, node_threshold=node_threshold,
            steps=steps, n_runs=n_runs, seed=seed,
        )
        for i, frac in enumerate(curve):
            records.append({
                "model": model_label,
                "seed_strategy": strat_label,
                "iteration": i,
                "reach_fraction": float(frac),
            })
        finals[f"{model_label} | {strat_label}"] = float(curve[-1])

    context = {
        "n_nodes": G.number_of_nodes(),
        "n_edges": G.number_of_edges(),
        "central_seeds": central_seeds,
        "random_seeds": list(random_seeds),
        "finals": finals,
    }
    return pd.DataFrame(records), context
