"""Statistical tests: Mann-Whitney U, permutation, bootstrap, Spearman."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sp_stats


def mann_whitney_test(
    group1: np.ndarray | pd.Series,
    group2: np.ndarray | pd.Series,
    label: str = "",
    alternative: str = "two-sided",
) -> dict:
    """Two-sample Mann-Whitney U test."""
    g1 = np.asarray(group1).ravel()
    g2 = np.asarray(group2).ravel()
    g1 = g1[~np.isnan(g1)]
    g2 = g2[~np.isnan(g2)]
    stat, p = sp_stats.mannwhitneyu(g1, g2, alternative=alternative)
    return {
        "test": "Mann-Whitney U",
        "label": label,
        "statistic": stat,
        "p_value": p,
        "n_group1": len(g1),
        "n_group2": len(g2),
        "median_group1": float(np.median(g1)),
        "median_group2": float(np.median(g2)),
        "significant_005": p < 0.05,
    }


def permutation_test(
    group1: np.ndarray | pd.Series,
    group2: np.ndarray | pd.Series,
    n_permutations: int = 10_000,
    label: str = "",
    seed: int = 42,
) -> dict:
    """Two-sample permutation test on difference in means."""
    g1 = np.asarray(group1, dtype=float).ravel()
    g2 = np.asarray(group2, dtype=float).ravel()
    g1 = g1[~np.isnan(g1)]
    g2 = g2[~np.isnan(g2)]

    observed_diff = np.mean(g1) - np.mean(g2)
    combined = np.concatenate([g1, g2])
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_permutations):
        rng.shuffle(combined)
        perm_diff = np.mean(combined[: len(g1)]) - np.mean(combined[len(g1):])
        if abs(perm_diff) >= abs(observed_diff):
            count += 1

    p = count / n_permutations
    return {
        "test": "Permutation",
        "label": label,
        "observed_diff": observed_diff,
        "p_value": p,
        "n_permutations": n_permutations,
        "n_group1": len(g1),
        "n_group2": len(g2),
        "significant_005": p < 0.05,
    }


def bootstrap_confidence_interval(
    data: np.ndarray | pd.Series,
    func=np.mean,
    n_bootstrap: int = 10_000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict:
    """Bootstrap confidence interval for a statistic."""
    data = np.asarray(data, dtype=float).ravel()
    data = data[~np.isnan(data)]
    rng = np.random.default_rng(seed)
    estimates = np.array([
        func(rng.choice(data, size=len(data), replace=True))
        for _ in range(n_bootstrap)
    ])
    alpha = (1 - ci) / 2
    return {
        "point_estimate": float(func(data)),
        "ci_lower": float(np.percentile(estimates, 100 * alpha)),
        "ci_upper": float(np.percentile(estimates, 100 * (1 - alpha))),
        "ci_level": ci,
        "n_bootstrap": n_bootstrap,
    }


def spearman_correlation_test(
    x: np.ndarray | pd.Series,
    y: np.ndarray | pd.Series,
    label: str = "",
) -> dict:
    """Spearman rank correlation with p-value."""
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    mask = ~(np.isnan(x) | np.isnan(y))
    x, y = x[mask], y[mask]
    rho, p = sp_stats.spearmanr(x, y)
    return {
        "test": "Spearman",
        "label": label,
        "rho": rho,
        "p_value": p,
        "n": len(x),
        "significant_005": p < 0.05,
    }
