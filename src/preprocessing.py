"""Data cleaning, transformation, and feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import mstats

from src.config import MIN_COVERAGE


def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute log-returns from a price DataFrame."""
    return np.log(prices / prices.shift(1)).iloc[1:]


def clean_price_data(
    prices: pd.DataFrame,
    min_coverage: float = MIN_COVERAGE,
) -> pd.DataFrame:
    """Drop tickers whose non-NaN fraction is below *min_coverage*."""
    coverage = prices.notna().mean()
    keep = coverage[coverage >= min_coverage].index
    dropped = coverage[coverage < min_coverage].index.tolist()
    if dropped:
        print(f"Dropped {len(dropped)} tickers with coverage < {min_coverage:.0%}: "
              f"{dropped[:10]}{'…' if len(dropped) > 10 else ''}")
    return prices[keep]


def filter_by_missing_ratio(
    df: pd.DataFrame,
    threshold: float = 0.10,
) -> pd.DataFrame:
    """Keep only columns with a missing ratio ≤ *threshold*."""
    missing = df.isna().mean()
    return df.loc[:, missing <= threshold]


def winsorize_returns(
    returns: pd.DataFrame,
    quantile: float = 0.01,
) -> pd.DataFrame:
    """Winsorize each column at (quantile, 1-quantile)."""
    return returns.apply(
        lambda s: pd.Series(
            mstats.winsorize(s.dropna(), limits=(quantile, quantile)),
            index=s.dropna().index,
        )
    ).reindex(returns.index)


def align_price_data(
    prices: pd.DataFrame,
    volume: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Align prices and volume to common tickers and dates."""
    common_tickers = prices.columns.intersection(volume.columns)
    common_dates = prices.index.intersection(volume.index)
    return prices.loc[common_dates, common_tickers], volume.loc[common_dates, common_tickers]


def compute_node_attributes(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    metadata: pd.DataFrame,
    market_returns: pd.Series | None = None,
) -> pd.DataFrame:
    """Compute per-ticker attributes for use as node features.

    Columns: ticker, sector, industry, market_cap, mean_volume,
    mean_return, volatility, beta_to_market, momentum_3m, momentum_12m,
    missing_ratio.
    """
    attrs = metadata.set_index("ticker").copy()
    tickers = returns.columns

    attrs["mean_return"] = returns[tickers].mean().reindex(attrs.index)
    attrs["volatility"] = returns[tickers].std().reindex(attrs.index)
    attrs["missing_ratio"] = prices[tickers].isna().mean().reindex(attrs.index)

    # Momentum
    last_price = prices[tickers].iloc[-1]
    if len(prices) >= 63:
        attrs["momentum_3m"] = (last_price / prices[tickers].iloc[-63] - 1).reindex(attrs.index)
    else:
        attrs["momentum_3m"] = np.nan
    if len(prices) >= 252:
        attrs["momentum_12m"] = (last_price / prices[tickers].iloc[-252] - 1).reindex(attrs.index)
    else:
        attrs["momentum_12m"] = np.nan

    # Beta to market
    if market_returns is not None:
        aligned = returns[tickers].dropna()
        mkt = market_returns.reindex(aligned.index).dropna()
        common = aligned.index.intersection(mkt.index)
        mkt_var = mkt.loc[common].var()
        if mkt_var > 0:
            betas = aligned.loc[common].apply(lambda s: s.cov(mkt.loc[common]) / mkt_var)
            attrs["beta_to_market"] = betas.reindex(attrs.index)
        else:
            attrs["beta_to_market"] = np.nan
    else:
        attrs["beta_to_market"] = np.nan

    return attrs.reset_index()
