"""Exploratory data analysis helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd


def missing_value_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return per-column missing count and ratio."""
    n_missing = df.isna().sum()
    ratio = df.isna().mean()
    return pd.DataFrame({
        "n_missing": n_missing,
        "missing_ratio": ratio,
        "n_total": len(df),
    }).sort_values("missing_ratio", ascending=False)


def outlier_summary(
    returns: pd.DataFrame,
    z_threshold: float = 5.0,
) -> pd.DataFrame:
    """Count outliers per ticker based on Z-score threshold."""
    z_scores = (returns - returns.mean()) / returns.std()
    n_outliers = (z_scores.abs() > z_threshold).sum()
    return pd.DataFrame({
        "n_outliers": n_outliers,
        "outlier_ratio": n_outliers / returns.notna().sum(),
        "z_threshold": z_threshold,
    }).sort_values("n_outliers", ascending=False)


def return_distribution_stats(returns: pd.DataFrame) -> pd.DataFrame:
    """Descriptive statistics for return distributions."""
    stats = returns.describe().T
    stats["skew"] = returns.skew()
    stats["kurtosis"] = returns.kurtosis()
    stats["iqr"] = stats["75%"] - stats["25%"]
    return stats.sort_values("std", ascending=False)


def data_quality_report(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
) -> pd.DataFrame:
    """Combined quality report: coverage, return stats, outliers."""
    coverage = prices.notna().mean().rename("coverage")
    first_date = prices.apply(lambda s: s.first_valid_index()).rename("first_date")
    last_date = prices.apply(lambda s: s.last_valid_index()).rename("last_date")
    vol = returns.std().rename("volatility")
    mean_ret = returns.mean().rename("mean_return")
    skew = returns.skew().rename("skew")
    kurt = returns.kurtosis().rename("kurtosis")

    report = pd.concat(
        [coverage, first_date, last_date, mean_ret, vol, skew, kurt],
        axis=1,
    )
    return report.sort_values("coverage", ascending=True)
