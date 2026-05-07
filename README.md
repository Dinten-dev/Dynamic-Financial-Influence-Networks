# Dynamic Financial Influence Networks

**Network-based analysis of shock propagation, market structure, and sector behavior in the stock market.**

*FHNW — Social Network Analysis Module*  
*Authors: Sahan Hatemo, Traver Dinten*

---

## Overview

This project examines stock markets as **dynamic networks**. Nodes represent individual stocks; edges represent statistical relationships (correlation, partial correlation, tail-risk co-exceedance, Granger causality). Networks are constructed over rolling windows to compare calm and stress market phases.

The goal is **not** financial forecasting, but a rigorous, multi-faceted social network analysis of market structure, centrality, communities, robustness, and temporal evolution.

## Research Questions

| # | Question |
|---|---------|
| F1 | How does global network structure change between calm and stress periods? |
| F2 | Which stocks are central shock senders, receivers, or bridges? |
| F3 | Do network communities match official sector labels? |
| F4 | How stable are network structures over time? |
| F5 | How do correlation, partial-correlation, and tail-risk networks differ? |
| F6 | How robust is the network to targeted vs. random node removal? |

## Repository Structure

```
├── README.md
├── requirements.txt
├── .gitignore
├── app.py                          # Streamlit dashboard
│
├── data/
│   ├── raw/                        # Downloaded OHLCV data (parquet)
│   ├── processed/                  # Cleaned prices, log-returns
│   └── external/                   # Metadata, market indices
│
├── notebooks/
│   ├── 01_data_download.ipynb      # Download & cache data
│   ├── 02_eda_data_validation.ipynb # EDA, cleaning, validation
│   ├── 03_network_construction.ipynb # Build 3 network types
│   ├── 04_global_network_analysis.ipynb # Global metrics, H1/H2 tests
│   ├── 05_centrality_analysis.ipynb # Centrality, H3/H4 tests
│   ├── 06_community_detection.ipynb # Louvain, NMI/ARI, sector comparison
│   ├── 07_temporal_network_analysis.ipynb # Rolling windows, edge stability
│   ├── 08_mst_analysis.ipynb       # Minimum Spanning Tree
│   ├── 09_robustness_analysis.ipynb # Random vs. targeted removal, H6
│   └── 10_results_for_report.ipynb # Collect report materials
│
├── src/
│   ├── config.py                   # Paths, parameters, constants
│   ├── tickers.py                  # S&P 500 ticker universe
│   ├── data_loader.py              # Download & I/O
│   ├── preprocessing.py            # Cleaning, log-returns, features
│   ├── eda.py                      # EDA helpers
│   ├── network_builder.py          # Correlation, partial corr, tail-risk, Granger
│   ├── metrics.py                  # Global & node-level metrics
│   ├── communities.py              # Louvain, NMI/ARI
│   ├── temporal.py                 # Rolling windows, Jaccard, drift
│   ├── robustness.py               # Node removal simulations
│   ├── visualization.py            # Plotting functions
│   └── statistics.py               # Hypothesis tests
│
├── outputs/
│   ├── figures/                    # All exported plots
│   ├── tables/                     # CSV result tables
│   └── networks/                   # GraphML files
│
└── report/
    ├── report_outline.md           # Report structure
    ├── report_figures/             # Curated figures for report
    └── findings_summary.md         # Key findings in markdown
```

## Setup

```bash
# 1. Clone the repository
git clone <repo-url>
cd Dynamic-Financial-Influence-Networks

# 2. Create virtual environment
python -m venv .venv
source .venv/bin/activate      # macOS/Linux
# .venv\Scripts\activate       # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

**Python version:** 3.10 or newer required.

## Data Pipeline

Run the notebooks **in order** — each depends on outputs from previous steps:

```
01_data_download.ipynb          → downloads raw data
02_eda_data_validation.ipynb    → cleans data, computes features
03_network_construction.ipynb   → builds example networks
04_global_network_analysis.ipynb → global metrics over time
05_centrality_analysis.ipynb    → node-level centrality
06_community_detection.ipynb    → community detection
07_temporal_network_analysis.ipynb → temporal evolution
08_mst_analysis.ipynb           → minimum spanning tree
09_robustness_analysis.ipynb    → robustness simulation
10_results_for_report.ipynb     → collect report materials
```

```bash
# Start Jupyter
jupyter lab

# After running all notebooks, start the dashboard
streamlit run app.py
```

## Dashboard

The Streamlit dashboard provides interactive exploration of pre-computed results:

1. **Project Overview** — description and research questions
2. **Data Quality** — missing values, distributions
3. **Network Explorer** — network visualizations by type and period
4. **Global Metrics** — density, clustering, components over time
5. **Centrality Rankings** — top stocks by centrality metric
6. **Communities** — community structure vs. sectors
7. **Robustness** — random vs. targeted node removal
8. **Key Findings** — summary of all results

> **Note:** The dashboard loads pre-computed outputs. Run notebooks 01–10 first.

## Reproducibility

- All data paths are **relative** — the project runs from any directory.
- Data is **cached as Parquet** — re-running notebooks skips the download if files exist.
- Random seeds are fixed where applicable (Louvain, robustness simulations).
- Failed ticker downloads are logged and skipped without crashing.

## Data Sources

- **Stock prices:** Yahoo Finance via [yfinance](https://github.com/ranaroussi/yfinance)  
  (free, no API key required)
- **Sector/industry labels:** Yahoo Finance company info
- **Academic use:** Data is used for educational purposes within the FHNW curriculum.

## Limitations

- **Survivorship bias:** Current S&P 500 constituents are used, not historical.
- **Adjusted close:** Retroactive adjustments may introduce subtle artifacts.
- **Correlation ≠ causation:** Edge definitions capture statistical association,
  not causal relationships (except the optional Granger network).
- **Rolling windows:** Temporal smoothing delays detection of regime changes.
- **Static thresholds:** The same correlation threshold is applied across regimes.