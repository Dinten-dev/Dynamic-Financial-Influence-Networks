"""Community detection and comparison with ground-truth sector labels."""

from __future__ import annotations

import community as community_louvain  # python-louvain
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def detect_louvain_communities(
    G: nx.Graph,
    resolution: float = 1.0,
    random_state: int = 42,
) -> dict[str, int]:
    """Detect communities using the Louvain algorithm.

    Returns a dict mapping node → community_id.
    """
    return community_louvain.best_partition(
        G, weight="weight", resolution=resolution, random_state=random_state,
    )


def compute_modularity(G: nx.Graph, partition: dict[str, int]) -> float:
    """Compute Newman modularity for a given partition."""
    return community_louvain.modularity(partition, G, weight="weight")


def compare_communities_to_sectors(
    partition: dict[str, int],
    sector_map: dict[str, str],
) -> dict[str, float]:
    """Compare detected communities with sector labels using NMI and ARI.

    Only nodes present in both mappings are considered.
    """
    common = set(partition.keys()) & set(sector_map.keys())
    if not common:
        return {"nmi": np.nan, "ari": np.nan}

    nodes = sorted(common)
    comm_labels = [partition[n] for n in nodes]
    sect_labels = [sector_map[n] for n in nodes]

    return {
        "nmi": normalized_mutual_info_score(sect_labels, comm_labels),
        "ari": adjusted_rand_score(sect_labels, comm_labels),
    }


def community_sector_crosstab(
    partition: dict[str, int],
    sector_map: dict[str, str],
) -> pd.DataFrame:
    """Cross-tabulation of community membership vs. sector."""
    common = set(partition.keys()) & set(sector_map.keys())
    df = pd.DataFrame({
        "ticker": list(common),
        "community": [partition[n] for n in common],
        "sector": [sector_map[n] for n in common],
    })
    return pd.crosstab(df["community"], df["sector"])
