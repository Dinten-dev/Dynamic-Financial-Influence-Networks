"""Data download, caching, and loading utilities."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import yfinance as yf
from tqdm import tqdm

from src.config import DATA_EXTERNAL, DATA_RAW, START_DATE, END_DATE

logger = logging.getLogger(__name__)


def download_ohlcv(
    tickers: list[str],
    start: str = START_DATE,
    end: str = END_DATE,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    """Download daily OHLCV data via yfinance.

    Returns
    -------
    prices : DataFrame
        Adjusted close prices, columns = tickers.
    volume : DataFrame
        Daily volume, columns = tickers.
    success : list[str]
        Tickers that were downloaded successfully.
    failed : list[str]
        Tickers that failed to download.
    """
    logger.info("Downloading %d tickers from %s to %s …", len(tickers), start, end)
    data = yf.download(
        tickers,
        start=start,
        end=end,
        group_by="ticker",
        auto_adjust=True,
        threads=True,
    )

    prices_dict: dict[str, pd.Series] = {}
    volume_dict: dict[str, pd.Series] = {}
    success: list[str] = []
    failed: list[str] = []

    for ticker in tqdm(tickers, desc="Processing tickers"):
        try:
            if len(tickers) == 1:
                ticker_data = data
            else:
                ticker_data = data[ticker]
            close = ticker_data["Close"].dropna()
            if len(close) < 100:
                raise ValueError(f"Only {len(close)} observations")
            prices_dict[ticker] = ticker_data["Close"]
            volume_dict[ticker] = ticker_data["Volume"]
            success.append(ticker)
        except Exception as exc:
            logger.warning("Skipping %s: %s", ticker, exc)
            failed.append(ticker)

    prices = pd.DataFrame(prices_dict)
    volume = pd.DataFrame(volume_dict)

    logger.info("Downloaded %d / %d tickers successfully.", len(success), len(tickers))
    if failed:
        logger.warning("Failed tickers: %s", failed)

    return prices, volume, success, failed


def load_ticker_metadata(tickers: list[str]) -> pd.DataFrame:
    """Fetch sector, industry, and market cap from yfinance info.

    Handles individual failures gracefully.
    """
    records: list[dict] = []
    for ticker in tqdm(tickers, desc="Loading metadata"):
        try:
            info = yf.Ticker(ticker).info
            records.append({
                "ticker": ticker,
                "company_name": info.get("shortName", ""),
                "sector": info.get("sector", "Unknown"),
                "industry": info.get("industry", "Unknown"),
                "market_cap": info.get("marketCap"),
            })
        except Exception as exc:
            logger.warning("Metadata failed for %s: %s", ticker, exc)
            records.append({
                "ticker": ticker,
                "company_name": "",
                "sector": "Unknown",
                "industry": "Unknown",
                "market_cap": None,
            })
    return pd.DataFrame(records)


def save_parquet(df: pd.DataFrame, path: Path) -> None:
    """Save a DataFrame as a Parquet file, creating parent dirs if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, engine="pyarrow")
    logger.info("Saved %s (%d rows × %d cols).", path.name, *df.shape)


def load_parquet(path: Path) -> pd.DataFrame:
    """Load a Parquet file and return a DataFrame."""
    if not path.exists():
        raise FileNotFoundError(f"Expected file not found: {path}")
    return pd.read_parquet(path, engine="pyarrow")
