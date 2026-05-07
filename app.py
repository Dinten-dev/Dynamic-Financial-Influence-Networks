"""Dynamic Financial Influence Networks — Streamlit Dashboard."""

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (
    DATA_PROCESSED, DATA_EXTERNAL, OUTPUT_FIGURES, OUTPUT_TABLES,
    OUTPUT_NETWORKS, STRESS_PERIODS, CORRELATION_THRESHOLD,
)

st.set_page_config(
    page_title="Dynamic Financial Influence Networks",
    page_icon="🕸️",
    layout="wide",
)


def _load_csv(path: Path):
    if path.exists():
        import pandas as pd
        return pd.read_csv(path)
    return None


def _load_parquet(path: Path):
    if path.exists():
        import pandas as pd
        return pd.read_parquet(path)
    return None


def _show_figure(name: str, caption: str = ""):
    path = OUTPUT_FIGURES / name
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.warning(f"Figure not found: `{name}`. Run the notebooks first.")


def _data_available() -> bool:
    return (DATA_PROCESSED / "log_returns.parquet").exists()


# ── Sidebar ───────────────────────────────────────────────────────────
tab = st.sidebar.radio("Navigation", [
    "🏠 Project Overview",
    "📊 Data Quality",
    "🕸️ Network Explorer",
    "📈 Global Metrics",
    "🎯 Centrality Rankings",
    "🧩 Communities",
    "🛡️ Robustness",
    "📋 Key Findings",
])


# ── 1. Project Overview ──────────────────────────────────────────────
if tab == "🏠 Project Overview":
    st.title("🕸️ Dynamic Financial Influence Networks")
    st.markdown("""
    **Network-based analysis of shock propagation, market structure, and
    sector behavior in the stock market.**

    *Authors: Sahan Hatemo, Traver Dinten — FHNW Social Network Analysis*
    """)

    st.subheader("Research Questions")
    st.markdown("""
    | # | Question |
    |---|---------|
    | F1 | How does network structure change between calm and stress periods? |
    | F2 | Which stocks are central shock senders, receivers, or bridges? |
    | F3 | Do network communities match official sector labels? |
    | F4 | How stable are network structures over time? |
    | F5 | How do correlation, partial-correlation, and tail-risk networks differ? |
    | F6 | How robust is the network to targeted vs. random node removal? |
    """)

    st.subheader("Data Basis")
    st.markdown("""
    - **150 S&P 500 stocks**, ~15 years of daily data (2011–2026)
    - **Source:** Yahoo Finance (yfinance)
    - **Network types:** Correlation, Partial Correlation, Tail-Risk, Granger
    - **Rolling windows:** 252 days (step 21 days)
    """)


# ── 2. Data Quality ──────────────────────────────────────────────────
elif tab == "📊 Data Quality":
    st.title("📊 Data Quality & EDA")

    if not _data_available():
        st.error("⚠️ Please run notebooks 01 and 02 first to generate the data.")
        st.stop()

    quality = _load_csv(OUTPUT_TABLES / "data_quality_summary.csv")
    if quality is not None:
        st.subheader("Data Quality Summary")
        st.dataframe(quality.describe(), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        _show_figure("missing_values_heatmap.png", "Missing Values Heatmap")
    with col2:
        _show_figure("return_distribution.png", "Return Distributions")

    _show_figure("volatility_distribution.png", "Volatility by Sector")
    _show_figure("price_evolution_stress.png", "Price Evolution with Stress Periods")


# ── 3. Network Explorer ──────────────────────────────────────────────
elif tab == "🕸️ Network Explorer":
    st.title("🕸️ Network Explorer")

    if not _data_available():
        st.error("⚠️ Please run notebooks 01–03 first.")
        st.stop()

    net_type = st.selectbox("Network Type", ["Correlation", "Partial Correlation", "Tail-Risk"])
    period = st.selectbox("Period", ["Calm (2019)", "Stress (2020)"])

    figure_map = {
        ("Correlation", "Calm (2019)"): "network_example_correlation.png",
        ("Correlation", "Stress (2020)"): "network_example_correlation.png",
        ("Partial Correlation", "Calm (2019)"): "network_example_partial_corr.png",
        ("Partial Correlation", "Stress (2020)"): "network_example_partial_corr.png",
        ("Tail-Risk", "Calm (2019)"): "network_example_tail_risk.png",
        ("Tail-Risk", "Stress (2020)"): "network_example_tail_risk.png",
    }

    fig_name = figure_map.get((net_type, period), "")
    if fig_name:
        _show_figure(fig_name, f"{net_type} Network — {period}")


# ── 4. Global Metrics ────────────────────────────────────────────────
elif tab == "📈 Global Metrics":
    st.title("📈 Global Network Metrics Over Time")

    metrics = _load_csv(OUTPUT_TABLES / "global_network_metrics.csv")
    if metrics is not None:
        st.dataframe(metrics.describe(), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        _show_figure("density_over_time.png", "Network Density")
        _show_figure("components_over_time.png", "Connected Components")
    with col2:
        _show_figure("clustering_over_time.png", "Clustering Coefficient")
        _show_figure("stress_vs_calm_global_metrics.png", "Calm vs Stress")


# ── 5. Centrality Rankings ───────────────────────────────────────────
elif tab == "🎯 Centrality Rankings":
    st.title("🎯 Centrality Analysis")

    centrality = _load_csv(OUTPUT_TABLES / "centrality_rankings.csv")
    if centrality is not None:
        metric = st.selectbox("Centrality Metric", ["eigenvector", "degree", "betweenness", "weighted_degree"])
        period_filter = st.selectbox("Period", ["stress", "calm"])
        filtered = centrality[centrality["period"] == period_filter].nlargest(20, metric)
        st.dataframe(filtered[["ticker", metric, "sector"]].reset_index(drop=True), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        _show_figure("top_central_nodes_stress.png", "Top Central Nodes (Stress)")
        _show_figure("market_cap_vs_centrality.png", "Market Cap vs Centrality")
    with col2:
        _show_figure("betweenness_bridge_nodes.png", "Bridge Nodes (Betweenness)")
        _show_figure("centrality_by_sector.png", "Centrality by Sector")


# ── 6. Communities ────────────────────────────────────────────────────
elif tab == "🧩 Communities":
    st.title("🧩 Community Detection")

    comm_metrics = _load_csv(OUTPUT_TABLES / "community_metrics.csv")
    if comm_metrics is not None:
        st.subheader("Community Metrics")
        st.dataframe(comm_metrics, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        _show_figure("community_network_calm.png", "Communities — Calm")
        _show_figure("modularity_over_time.png", "Modularity Over Time")
    with col2:
        _show_figure("community_network_stress.png", "Communities — Stress")
        _show_figure("community_sector_heatmap.png", "Community × Sector")


# ── 7. Robustness ────────────────────────────────────────────────────
elif tab == "🛡️ Robustness":
    st.title("🛡️ Network Robustness")

    _show_figure("robustness_random_vs_targeted.png", "Random vs. Targeted Node Removal")

    robustness = _load_csv(OUTPUT_TABLES / "robustness_results.csv")
    if robustness is not None:
        st.subheader("Critical Removal Fractions")
        for strategy in robustness["strategy"].unique():
            sub = robustness[robustness["strategy"] == strategy]
            below = sub[sub["giant_component_fraction"] < 0.5]
            if len(below) > 0:
                val = f"{below.iloc[0]['fraction_removed']:.1%}"
            else:
                val = "Never below 50%"
            st.metric(strategy.replace("_", " ").title(), val)


# ── 8. Key Findings ──────────────────────────────────────────────────
elif tab == "📋 Key Findings":
    st.title("📋 Key Findings")

    findings_path = ROOT / "report" / "findings_summary.md"
    if findings_path.exists():
        st.markdown(findings_path.read_text())
    else:
        st.warning("Run notebook 10 to generate findings_summary.md.")

    results = _load_csv(OUTPUT_TABLES / "final_key_results.csv")
    if results is not None:
        st.subheader("Summary Table")
        st.dataframe(results, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        _show_figure("mst_calm_period.png", "MST — Calm")
    with col2:
        _show_figure("mst_stress_period.png", "MST — Stress")
