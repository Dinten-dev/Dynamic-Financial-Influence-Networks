"""Project-wide configuration: paths, parameters, and constants."""

from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT_DIR / "data" / "raw"
DATA_PROCESSED = ROOT_DIR / "data" / "processed"
DATA_EXTERNAL = ROOT_DIR / "data" / "external"
OUTPUT_FIGURES = ROOT_DIR / "outputs" / "figures"
OUTPUT_TABLES = ROOT_DIR / "outputs" / "tables"
OUTPUT_NETWORKS = ROOT_DIR / "outputs" / "networks"
REPORT_DIR = ROOT_DIR / "report"
REPORT_IMAGES = REPORT_DIR / "images"

# ── Data parameters ───────────────────────────────────────────────────
START_DATE = "2011-01-01"
END_DATE = "2026-05-01"
MIN_COVERAGE = 0.90  # minimum fraction of non-NaN trading days per ticker
N_TICKERS = 150

# ── Network construction ──────────────────────────────────────────────
CORRELATION_THRESHOLD = 0.3
PARTIAL_CORR_ALPHA = 0.01  # Graphical Lasso regularization
TAIL_RISK_QUANTILE = 0.05  # bottom 5 % for co-exceedance
GRANGER_MAX_LAG = 5
GRANGER_SIGNIFICANCE = 0.05

# ── Rolling windows ──────────────────────────────────────────────────
ROLLING_WINDOW = 252   # ~1 trading year
ROLLING_STEP = 21      # ~1 trading month

# ── Stress periods (inclusive date ranges) ────────────────────────────
STRESS_PERIODS = {
    "COVID-19 Crash": ("2020-02-19", "2020-06-08"),
    "2022 Inflation / Rate Hikes": ("2022-01-03", "2022-10-12"),
    "2018 Q4 Sell-off": ("2018-10-01", "2018-12-24"),
    "2015-16 China Slowdown": ("2015-08-10", "2016-02-11"),
    "2023 Regional Banking Stress": ("2023-03-01", "2023-05-31"),
}

# ── Market reference tickers ─────────────────────────────────────────
MARKET_INDEX = "SPY"
VOLATILITY_INDEX = "^VIX"

# ── Visualization defaults ───────────────────────────────────────────
FIGURE_DPI = 150
FIGURE_FORMAT = "png"
DEFAULT_FIGSIZE = (12, 8)
SECTOR_COLORS = {
    "Technology": "#1f77b4",
    "Health Care": "#2ca02c",
    "Financials": "#ff7f0e",
    "Consumer Discretionary": "#d62728",
    "Communication Services": "#9467bd",
    "Industrials": "#8c564b",
    "Consumer Staples": "#e377c2",
    "Energy": "#7f7f7f",
    "Utilities": "#bcbd22",
    "Real Estate": "#17becf",
    "Materials": "#aec7e8",
}
