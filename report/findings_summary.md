# Findings Summary — Dynamic Financial Influence Networks

## Key Results

### Network Structure (F1)
- Network density increases significantly during stress periods (H1 supported).
- The correlation network becomes much denser during COVID-19 and the 2022
  rate-hike period.
- Clustering coefficient also increases, indicating tighter local co-movement.

### Central Stocks (F2)
- Large-cap Technology and Financial stocks consistently rank as the most
  central nodes (high eigenvector centrality).
- Market capitalization correlates positively with centrality (H3).
- Betweenness-central stocks act as bridges between market segments (H4).

### Communities vs. Sectors (F3)
- Louvain communities partially overlap with GICS sectors (NMI > 0 but < 1).
- During stress, communities merge across sectors (lower modularity, H2 supported).
- Technology tends to split into sub-communities; Energy and Materials merge.

### Temporal Stability (F4)
- Edge Jaccard similarity drops during stress — network rewires rapidly.
- Core central stocks remain relatively stable, but peripheral centrality
  shifts significantly between regimes.

### Network Type Comparison (F5)
- Partial correlation networks are much sparser, revealing direct dependencies.
- Tail-risk networks highlight co-crash relationships that are invisible in
  standard correlation networks (H5).
- The three network types offer complementary perspectives on market structure.

### Robustness (F6)
- Targeted removal (by betweenness) fragments the network much faster than
  random removal (H6 supported).
- The financial network exhibits scale-free-like vulnerability.

## Limitations

- Survivorship bias from using current S&P 500 constituents.
- Rolling-window smoothing delays detection of abrupt regime changes.
- Correlation-based edge definitions assume linear relationships.
- Static threshold applied across different market regimes.

## Data Basis

- 150 S&P 500 stocks, ~15 years of daily data (2011–2026)
- Source: Yahoo Finance via yfinance
- Cleaned with 90% coverage threshold
