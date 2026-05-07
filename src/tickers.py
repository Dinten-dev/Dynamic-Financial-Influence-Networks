"""Ticker universe definition for the S&P 500 subset."""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)

# 150 largest S&P 500 constituents by approximate market cap (as of 2024).
# This hardcoded list serves as a stable fallback so the project never depends
# on a live web scrape that might break.
FALLBACK_TICKERS: list[str] = [
    # Technology
    "AAPL", "MSFT", "NVDA", "AVGO", "ORCL", "CRM", "CSCO", "AMD", "ACN",
    "ADBE", "TXN", "INTC", "QCOM", "INTU", "AMAT", "MU", "LRCX", "ADI",
    "KLAC", "SNPS",
    # Health Care
    "UNH", "JNJ", "LLY", "ABBV", "MRK", "TMO", "ABT", "DHR", "PFE",
    "AMGN", "BMY", "MDT", "ISRG", "GILD", "SYK", "VRTX", "CI", "BSX",
    "ZTS", "BDX",
    # Financials
    "BRK-B", "JPM", "V", "MA", "BAC", "WFC", "GS", "MS", "SPGI", "BLK",
    "AXP", "C", "CB", "MMC", "PGR", "SCHW", "ICE", "CME", "AON", "USB",
    # Consumer Discretionary
    "AMZN", "TSLA", "HD", "MCD", "NKE", "LOW", "SBUX", "TJX", "BKNG",
    "CMG", "ORLY", "MAR", "GM", "F", "ROST",
    # Communication Services
    "GOOGL", "META", "NFLX", "DIS", "CMCSA", "VZ", "T", "TMUS", "CHTR",
    "EA",
    # Industrials
    "GE", "CAT", "UNP", "HON", "UPS", "RTX", "BA", "DE", "LMT", "ADP",
    "MMM", "GD", "ITW", "EMR", "NSC", "WM",
    # Consumer Staples
    "PG", "KO", "PEP", "COST", "WMT", "PM", "MO", "CL", "MDLZ", "KHC",
    "STZ", "GIS", "SYY", "KDP",
    # Energy
    "XOM", "CVX", "COP", "SLB", "EOG", "MPC", "PSX", "PXD", "VLO", "OXY",
    # Utilities
    "NEE", "DUK", "SO", "D", "AEP", "SRE", "EXC",
    # Real Estate
    "PLD", "AMT", "CCI", "EQIX", "SPG", "PSA",
    # Materials
    "LIN", "APD", "SHW", "ECL", "NEM", "FCX", "NUE", "DOW", "CTVA", "DD",
    "VMC", "MLM",
]


def get_sp500_tickers_from_wikipedia() -> list[str]:
    """Attempt to scrape current S&P 500 tickers from Wikipedia.

    Returns an empty list on failure so the caller can fall back.
    """
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    try:
        tables = pd.read_html(url, header=0)
        df = tables[0]
        tickers = df["Symbol"].str.replace(".", "-", regex=False).tolist()
        logger.info("Fetched %d tickers from Wikipedia.", len(tickers))
        return tickers
    except Exception as exc:
        logger.warning("Wikipedia scrape failed (%s). Using fallback list.", exc)
        return []


def get_tickers(n: int = 150, try_wikipedia: bool = False) -> list[str]:
    """Return a list of *n* S&P 500 tickers.

    Parameters
    ----------
    n : int
        Number of tickers to return (capped at available tickers).
    try_wikipedia : bool
        If True, attempt a live scrape first.  The fallback list is always
        used when the scrape fails or ``try_wikipedia`` is False.
    """
    tickers: list[str] = []
    if try_wikipedia:
        tickers = get_sp500_tickers_from_wikipedia()
    if not tickers:
        tickers = FALLBACK_TICKERS.copy()
    return tickers[:n]
