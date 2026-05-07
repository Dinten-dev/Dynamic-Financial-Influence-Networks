# Findings Summary — Dynamic Financial Influence Networks

> This file is populated by running `notebooks/10_results_for_report.ipynb`.

## Key Results

*To be generated after running all analysis notebooks.*

## Hypothesis Test Results

| ID | Hypothesis | Method | Result |
|----|-----------|--------|--------|
| H1 | Stress periods have higher network density | Mann-Whitney U | *pending* |
| H2 | Stress periods have lower modularity | Mann-Whitney U | *pending* |
| H3 | Large-cap stocks have higher eigenvector centrality | Spearman ρ | *pending* |
| H4 | Bridge nodes have high betweenness | Qualitative | *pending* |
| H5 | Tail-risk networks differ from correlation networks | Structural comparison | *pending* |
| H6 | Targeted removal fragments network faster | Mann-Whitney U | *pending* |

## Limitations

- Survivorship bias (current S&P 500 constituents)
- Rolling-window temporal smoothing
- Correlation-based edges assume linear relationships
- Static thresholds across regimes

## Data Basis

- 150 S&P 500 stocks
- ~15 years daily data (2011–2026)
- Source: Yahoo Finance via yfinance
