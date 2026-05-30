"""Network construction: correlation, partial correlation, tail-risk, and Granger."""

from __future__ import annotations

import logging
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from sklearn.covariance import GraphicalLassoCV

from src.config import (
    CORRELATION_THRESHOLD,
    GRANGER_MAX_LAG,
    GRANGER_SIGNIFICANCE,
    PARTIAL_CORR_ALPHA,
    TAIL_RISK_QUANTILE,
)

logger = logging.getLogger(__name__)


# ── Thresholding ──────────────────────────────────────────────────────

def threshold_matrix(
    matrix: pd.DataFrame,
    method: str = "abs",
    value: float = CORRELATION_THRESHOLD,
) -> pd.DataFrame:
    """Zero out entries below a threshold.

    Parameters
    ----------
    method : {"abs", "quantile", "top_k"}
        ``"abs"``     – keep entries whose absolute value ≥ *value*.
        ``"quantile"``– keep entries above the *value*-th quantile.
        ``"top_k"``   – per row, keep the *value* largest (int).
    """
    arr = matrix.to_numpy(copy=True)
    np.fill_diagonal(arr, 0)
    mat = pd.DataFrame(arr, index=matrix.index, columns=matrix.columns)

    if method == "abs":
        mat[mat.abs() < value] = 0
    elif method == "quantile":
        vals = mat.to_numpy()
        q = np.nanquantile(vals[vals != 0], value)
        mat[mat.abs() < q] = 0
    elif method == "top_k":
        k = int(value)
        for i in range(len(mat)):
            row = mat.iloc[i].abs()
            cutoff = row.nlargest(k).iloc[-1] if len(row) >= k else 0
            mat.iloc[i][row < cutoff] = 0
    else:
        raise ValueError(f"Unknown threshold method: {method}")
    return mat


def _matrix_to_graph(
    matrix: pd.DataFrame,
    node_attrs: pd.DataFrame | None = None,
) -> nx.Graph:
    """Convert a symmetric weight matrix to a NetworkX graph."""
    G = nx.Graph()
    tickers = matrix.columns.tolist()
    G.add_nodes_from(tickers)

    if node_attrs is not None and "ticker" in node_attrs.columns:
        attr_dict = node_attrs.set_index("ticker").to_dict(orient="index")
        for ticker in tickers:
            if ticker in attr_dict:
                for k, v in attr_dict[ticker].items():
                    G.nodes[ticker][k] = v

    for i, t1 in enumerate(tickers):
        for j in range(i + 1, len(tickers)):
            t2 = tickers[j]
            w = matrix.iloc[i, j]
            if w != 0 and not np.isnan(w):
                G.add_edge(t1, t2, weight=float(w))
    return G


# ── Network builders ─────────────────────────────────────────────────

def build_correlation_network(
    returns: pd.DataFrame,
    threshold: float = CORRELATION_THRESHOLD,
    node_attrs: pd.DataFrame | None = None,
) -> nx.Graph:
    """Build a Pearson-correlation network from log-returns."""
    corr = returns.corr(method="pearson")
    corr_t = threshold_matrix(corr, method="abs", value=threshold)
    return _matrix_to_graph(corr_t, node_attrs)


def build_partial_correlation_network(
    returns: pd.DataFrame,
    alpha: float = PARTIAL_CORR_ALPHA,
    node_attrs: pd.DataFrame | None = None,
) -> nx.Graph:
    """Build a partial-correlation network via Graphical Lasso."""
    clean = returns.dropna()
    if len(clean) < len(returns.columns):
        logger.warning(
            "Fewer observations (%d) than variables (%d); "
            "partial correlation may be unreliable.",
            len(clean), len(returns.columns),
        )

    try:
        model = GraphicalLassoCV(alphas=5, cv=5, max_iter=500)
        model.fit(clean.values)
        precision = model.precision_
    except Exception as exc:
        logger.warning("GraphicalLassoCV failed (%s); falling back to ledoit-wolf.", exc)
        from sklearn.covariance import LedoitWolf
        model = LedoitWolf()
        model.fit(clean.values)
        precision = np.linalg.inv(model.covariance_)

    # Partial correlation = -P_ij / sqrt(P_ii * P_jj)
    d = np.sqrt(np.diag(precision))
    partial_corr = -precision / np.outer(d, d)
    np.fill_diagonal(partial_corr, 0)

    pcorr_df = pd.DataFrame(partial_corr, index=returns.columns, columns=returns.columns)
    # Keep only edges with |partial_corr| > small threshold to stay sparse
    pcorr_df[pcorr_df.abs() < 0.05] = 0
    return _matrix_to_graph(pcorr_df, node_attrs)


def build_tail_risk_network(
    returns: pd.DataFrame,
    quantile: float = TAIL_RISK_QUANTILE,
    node_attrs: pd.DataFrame | None = None,
) -> nx.Graph:
    """Build a co-exceedance tail-risk network.

    An edge weight is the fraction of days where both stocks had returns
    below their respective *quantile*-th percentile simultaneously.
    """
    thresholds = returns.quantile(quantile)
    exceedance = returns.lt(thresholds)  # True when return < threshold
    n_days = len(exceedance)
    tickers = returns.columns

    co_exceed = pd.DataFrame(0.0, index=tickers, columns=tickers)
    for i, t1 in enumerate(tickers):
        for j in range(i + 1, len(tickers)):
            t2 = tickers[j]
            joint = (exceedance[t1] & exceedance[t2]).sum() / n_days
            co_exceed.iloc[i, j] = joint
            co_exceed.iloc[j, i] = joint

    # Keep only pairs with co-exceedance above the expected rate under independence
    expected = quantile * quantile
    co_exceed[co_exceed <= expected * 2] = 0  # at least 2× the independent baseline

    return _matrix_to_graph(co_exceed, node_attrs)


def build_granger_network(
    returns: pd.DataFrame,
    max_lag: int = GRANGER_MAX_LAG,
    significance: float = GRANGER_SIGNIFICANCE,
    max_pairs: int = 2000,
    node_attrs: pd.DataFrame | None = None,
) -> nx.DiGraph:
    """Build a directed Granger-causality network.

    To keep computation tractable, only the *max_pairs* most correlated
    pairs are tested.

    Parameters
    ----------
    max_pairs : int
        Limit the number of pair-wise Granger tests.
    """
    from statsmodels.tsa.stattools import grangercausalitytests

    G = nx.DiGraph()
    tickers = returns.columns.tolist()
    G.add_nodes_from(tickers)

    if node_attrs is not None and "ticker" in node_attrs.columns:
        attr_dict = node_attrs.set_index("ticker").to_dict(orient="index")
        for ticker in tickers:
            if ticker in attr_dict:
                for k, v in attr_dict[ticker].items():
                    G.nodes[ticker][k] = v

    # Pre-select pairs by absolute correlation to limit computation
    corr_arr = returns.corr().abs().to_numpy(copy=True)
    np.fill_diagonal(corr_arr, 0)
    corr = pd.DataFrame(corr_arr, index=tickers, columns=tickers)
    pairs = []
    for i, t1 in enumerate(tickers):
        for j in range(i + 1, len(tickers)):
            pairs.append((t1, tickers[j], corr.iloc[i, j]))
    pairs.sort(key=lambda x: x[2], reverse=True)
    pairs = pairs[:max_pairs]

    tested = 0
    for t1, t2, _ in pairs:
        for cause, effect in [(t1, t2), (t2, t1)]:
            try:
                data = pd.concat(
                    [returns[effect], returns[cause]], axis=1
                ).dropna()
                if len(data) < max_lag + 20:
                    continue
                result = grangercausalitytests(data.values, maxlag=max_lag, verbose=False)
                min_p = min(
                    result[lag][0]["ssr_ftest"][1]
                    for lag in range(1, max_lag + 1)
                )
                if min_p < significance:
                    best_lag = min(
                        range(1, max_lag + 1),
                        key=lambda l: result[l][0]["ssr_ftest"][1],
                    )
                    G.add_edge(cause, effect, weight=1 - min_p, p_value=min_p, lag=best_lag)
                    tested += 1
            except Exception:
                continue

    logger.info("Granger network: %d directed edges from %d pair tests.", G.number_of_edges(), tested)
    return G


# ── Rolling windows ──────────────────────────────────────────────────

def build_rolling_networks(
    returns: pd.DataFrame,
    window: int,
    step: int,
    network_type: str = "correlation",
    threshold: float = CORRELATION_THRESHOLD,
    node_attrs: pd.DataFrame | None = None,
) -> list[tuple[str, str, nx.Graph]]:
    """Build a network for each rolling window.

    Returns a list of (start_date, end_date, Graph) tuples.
    """
    builders = {
        "correlation": lambda r: build_correlation_network(r, threshold, node_attrs),
        "partial_correlation": lambda r: build_partial_correlation_network(r, node_attrs=node_attrs),
        "tail_risk": lambda r: build_tail_risk_network(r, node_attrs=node_attrs),
    }
    if network_type not in builders:
        raise ValueError(f"Unknown network_type: {network_type}")

    build_fn = builders[network_type]
    results: list[tuple[str, str, nx.Graph]] = []

    for start in range(0, len(returns) - window + 1, step):
        end = start + window
        sub = returns.iloc[start:end]
        start_date = str(sub.index[0].date())
        end_date = str(sub.index[-1].date())
        try:
            G = build_fn(sub)
            results.append((start_date, end_date, G))
        except Exception as exc:
            logger.warning("Window %s–%s failed: %s", start_date, end_date, exc)

    logger.info("Built %d rolling %s networks.", len(results), network_type)
    return results


# ── I/O ───────────────────────────────────────────────────────────────

def save_graph(G: nx.Graph, path: Path) -> None:
    """Save a graph as GraphML."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(G, str(path))
    logger.info("Saved graph to %s (%d nodes, %d edges).", path.name, G.number_of_nodes(), G.number_of_edges())


def load_graph(path: Path) -> nx.Graph:
    """Load a graph from GraphML."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Graph file not found: {path}")
    return nx.read_graphml(str(path))
