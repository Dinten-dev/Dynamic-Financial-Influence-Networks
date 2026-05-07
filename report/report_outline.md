# Dynamic Financial Influence Networks — Report Outline

## 1. Introduction

- **Motivation:** Financial markets are complex adaptive systems where stocks
  interact through shared information, investor behavior, and macroeconomic
  exposure.  Modeling these interactions as networks enables structural insights
  beyond traditional pairwise analysis.
- **Goal:** Apply diverse social network analysis methods to stock market data
  to understand market structure, identify central actors, detect communities,
  assess robustness, and track temporal evolution.
- **Scope:** Focus on network analysis, not financial prediction.

## 2. Data

- **Source:** Yahoo Finance via yfinance (daily OHLCV data)
- **Universe:** 150 largest S&P 500 constituents
- **Period:** 2011–2026 (~15 years, ~3,700 trading days)
- **Attributes:** Sector, industry, market cap, volatility, beta, momentum
- **Reference indices:** SPY (market), VIX (volatility)
- **Validation:** Missing value analysis, outlier detection, plausibility checks
  (negative prices, known stress events visible), coverage filtering (≥90%)
- **Transformation:** Log-returns, forward-filling (max 5 days)

## 3. Methodology

### 3.1 Network Model
- **Nodes:** Individual stocks (tickers)
- **Edges:** Statistical relationships between stock returns
- **Node attributes:** Sector, market cap, volatility, beta, momentum

### 3.2 Network Types
1. **Correlation Network** — Pearson correlation, threshold ≥ 0.3
2. **Partial Correlation Network** — Graphical Lasso, sparse direct dependencies
3. **Tail-Risk Network** — Co-exceedance below 5th percentile
4. **Granger Causality Network** — Directed, lagged influence (optional)

### 3.3 Rolling Windows
- Window size: 252 trading days (~1 year)
- Step size: 21 trading days (~1 month)
- Each window produces a separate network instance

### 3.4 Stress Period Definition
- COVID-19 Crash: 2020-02-19 to 2020-06-08
- 2022 Inflation/Rate Hikes: 2022-01-03 to 2022-10-12
- 2018 Q4 Sell-off: 2018-10-01 to 2018-12-24
- 2015-16 China Slowdown: 2015-08-10 to 2016-02-11

### 3.5 Statistical Tests
- Mann-Whitney U (non-parametric two-sample)
- Permutation tests (distribution-free)
- Spearman rank correlation
- Bootstrap confidence intervals

## 4. Analyses and Results

### 4.1 Exploratory Data Analysis
- Missing value heatmap
- Return and volatility distributions
- Outlier detection
- Known stress events verified
- Cleaning decisions documented

### 4.2 Global Network Structure
- Density, clustering, components over time
- **H1 test:** Stress → higher density (Mann-Whitney U)
- **H2 test:** Stress → lower modularity (Mann-Whitney U)

### 4.3 Centrality Analysis
- Degree, eigenvector, betweenness, weighted degree
- Top-10 rankings per market regime
- **H3 test:** Market cap correlates with centrality (Spearman)
- **H4:** Betweenness identifies sector-bridging stocks

### 4.4 Community Detection
- Louvain algorithm with modularity optimization
- NMI and ARI comparison with GICS sectors
- Community × sector cross-tabulation
- Modularity evolution over time

### 4.5 Temporal Evolution
- Edge Jaccard similarity between consecutive windows
- Centrality drift (top-20 overlap, rank correlation)
- Community persistence analysis

### 4.6 Minimum Spanning Tree
- Correlation → distance → MST construction
- Hub identification in reduced market topology
- Calm vs. stress MST comparison
- Sector homophily in the tree

### 4.7 Robustness Analysis
- Random vs. targeted (degree, betweenness) node removal
- Giant component fragmentation curves
- **H6 test:** Targeted removal degrades network faster

### 4.8 Comparison of Network Definitions
- Structural differences: correlation vs. partial correlation vs. tail-risk
- Density, sparsity, clustering across types
- Complementary insights from each definition

## 5. Discussion

- **Key findings** from each analysis with cross-references
- **Plausibility assessment** — do results align with financial theory?
- **Limitations:**
  - Survivorship bias
  - Stationarity assumption within windows
  - Threshold sensitivity
  - Linear correlation limitations
  - Static sector labels vs. evolving business models

## 6. Outlook

- **Intraday data:** Higher-frequency networks could reveal faster dynamics
- **Options / derivatives data:** Implied volatility as alternative edge weights
- **Multiplex networks:** Layer correlation, tail-risk, and Granger into one
  multi-layer graph
- **Dynamic community detection:** Track community membership continuously
- **Real-time risk dashboard:** Extend the Streamlit app with live data
- **Graph Neural Networks:** Learn node embeddings for anomaly detection
- **Alternative edge definitions:** Transfer entropy, mutual information,
  copula-based tail dependencies
- **Cross-market analysis:** Include bonds, commodities, currencies for
  systemic risk assessment
- **Regime detection:** Endogenous regime classification (e.g., Hidden Markov
  Models) instead of predefined stress periods

## 7. Conclusion

Summary of contributions, limitations, and practical implications for
network-based financial market analysis.
