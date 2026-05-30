# Dynamic Financial Influence Networks

**Network-based analysis of shock propagation, market structure, and sector behavior in the stock market.**

*FHNW — Social Network Analysis Module*  
*Authors: Sahan Hatemo, Traver Dinten*

---

## Overview

This project examines stock markets as **dynamic networks**. Nodes represent individual stocks; edges represent statistical relationships (correlation, partial correlation, tail-risk co-exceedance). Networks are constructed over rolling windows to compare calm and stress market phases.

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
| F7 | Can structural heuristics predict future co-movement edges? |
| F8 | Do shocks propagate further when seeded at central nodes? |

## Report

The full written report is a static HTML page:

```
report/index.html
```

Open it in any browser to read the complete analysis, including all figures, hypothesis results, and discussion.

After running notebooks 01–11, run **notebook 12** to copy the latest figures from `outputs/figures/` into `report/images/`.

## Repository Structure

```
├── README.md
├── requirements.txt
├── .gitignore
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
│   ├── 10_link_prediction.ipynb    # Link prediction, H7
│   ├── 11_diffusion.ipynb          # Shock propagation, H8
│   └── 12_results_for_report.ipynb # Publish figures to report site
│
├── src/
│   ├── config.py                   # Paths, parameters, constants
│   ├── tickers.py                  # S&P 500 ticker universe
│   ├── data_loader.py              # Download & I/O
│   ├── preprocessing.py            # Cleaning, log-returns, features
│   ├── eda.py                      # EDA helpers
│   ├── network_builder.py          # Correlation, partial corr, tail-risk
│   ├── metrics.py                  # Global & node-level metrics
│   ├── communities.py              # Louvain, NMI/ARI
│   ├── temporal.py                 # Rolling windows, Jaccard, drift
│   ├── robustness.py               # Node removal simulations
│   ├── visualization.py            # Plotting functions
│   ├── statistics.py               # Hypothesis tests
│   ├── link_prediction.py          # Link prediction heuristics
│   └── diffusion.py                # Diffusion / shock propagation (ndlib)
│
├── outputs/
│   ├── figures/                    # All exported plots
│   ├── tables/                     # CSV result tables
│   └── networks/                   # GraphML files
│
└── report/
    ├── report_outline.md           # Report structure
    ├── report.md                   # Report draft (markdown)
    ├── index.html                  # Main report page
    ├── style.css
    └── images/                     # Figures (published by notebook 12)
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
10_link_prediction.ipynb        → link prediction (H7)
11_diffusion.ipynb              → shock propagation (H8)
12_results_for_report.ipynb     → publish figures to report site
```

```bash
# Start Jupyter
jupyter lab
```

## Reproducibility

- All data paths are **relative** — the project runs from any directory.
- Data is **cached as Parquet** — re-running notebooks skips the download if files exist.
- Random seeds are fixed where applicable (Louvain, robustness simulations).
- Failed ticker downloads are logged and skipped without crashing.

## Data Sources

- **Stock prices:** Yahoo Finance via [yfinance](https://github.com/ranaroussi/yfinance)  
  (free, no API key required)
- **Sector/industry labels:** Yahoo Finance company info
- **Academic use:** Data is used for educational purposes