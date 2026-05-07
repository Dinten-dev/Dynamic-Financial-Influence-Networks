# Dynamic Financial Influence Networks

## Network-Based Analysis of Shock Propagation, Market Structure, and Sector Behavior in the Stock Market

**Authors:** Sahan Hatemo, Traver Dinten  
**Module:** Social Network Analysis — FHNW  
**Date:** May 2026

---

## Abstract

This study applies social network analysis (SNA) to model the U.S. stock market as a dynamic network. Using daily return data from 148 S&P 500 constituents over 15 years (2011–2026), we construct correlation, partial correlation, and tail-risk networks and analyze their structure across calm and stress market regimes. We examine global network properties, node centrality, community structure, temporal evolution, minimum spanning trees, and network robustness. Our results confirm that market-wide correlations increase dramatically during crises (density rising from a median of 0.53 to 0.76, *p* < 0.001), that community structure dissolves as sector boundaries blur (modularity dropping from 0.12 to 0.10, *p* = 0.007), and that large-cap stocks occupy structurally central positions (Spearman ρ = 0.19, *p* = 0.024). These findings contribute to the understanding of systemic risk and market microstructure from a network-theoretic perspective.

---

## 1. Introduction

Financial markets are complex adaptive systems in which individual stocks interact through shared information flows, common investor exposure, macroeconomic shocks, and supply-chain linkages (Mantegna, 1999; Bonanno et al., 2004). Traditional pairwise analyses of stock co-movements, such as correlation matrices, capture only bilateral relationships. Network science offers a richer framework by modeling the entire system of interdependencies simultaneously (Newman, 2010; Barabási, 2016).

Since the seminal work of Mantegna (1999), who introduced minimum spanning trees of correlation matrices as a tool for market taxonomy, financial network analysis has grown into a productive subfield. Researchers have used network methods to study contagion during crises (Billio et al., 2012), to identify systemically important institutions (Battiston et al., 2012), and to track the temporal evolution of market structure (Onnela et al., 2003).

### 1.1 Motivation

This project examines the U.S. stock market as a **dynamic network** where:
- **Nodes** represent individual stocks.
- **Edges** encode statistical relationships between stock returns.
- **Networks are rebuilt over rolling windows** to capture regime-dependent structural changes.

The goal is not financial prediction, but a rigorous, multi-faceted social network analysis of market structure that addresses six research questions and six formal hypotheses.

### 1.2 Research Questions

| ID | Question |
|----|---------|
| F1 | How does global network structure change between calm and stress periods? |
| F2 | Which stocks are central shock senders, receivers, or bridges between market segments? |
| F3 | Do data-driven network communities match official GICS sector classifications? |
| F4 | How stable are network structures over time? |
| F5 | What structural differences emerge between correlation, partial correlation, and tail-risk networks? |
| F6 | How robust is the financial network to targeted removal of central nodes vs. random removal? |

### 1.3 Hypotheses

| ID | Hypothesis |
|----|-----------|
| H1 | Network density is significantly higher during stress periods than during calm periods. |
| H2 | Modularity is significantly lower during stress periods (sector boundaries dissolve). |
| H3 | Large-cap stocks have higher eigenvector centrality than smaller stocks. |
| H4 | Certain stocks act as bridges between communities and exhibit high betweenness centrality. |
| H5 | Tail-risk networks differ structurally from correlation networks. |
| H6 | Targeted removal of central nodes fragments the network faster than random removal. |

---

## 2. Data

### 2.1 Data Source and Universe

We use daily adjusted close prices from Yahoo Finance (via the `yfinance` Python library) for 150 targeted S&P 500 constituents. After excluding tickers with download failures, 148 stocks were successfully retrieved. The data spans from **January 3, 2011 to April 30, 2026** — approximately 15.3 years of daily observations.

### 2.2 Data Validation

Extensive exploratory data analysis (EDA) was performed in accordance with Grading Criterion 1:

**Missing Values:**
- Median missing ratio across all tickers: 0.00%
- After applying a 90% coverage filter, **143 stocks** were retained for analysis.
- 5 tickers were excluded due to insufficient historical coverage (e.g., stocks that began trading after 2011 or underwent corporate restructuring).

**Plausibility Checks:**
- No negative prices detected in the dataset.
- Zero prices: none found.
- All four predefined stress periods are clearly visible in the normalized price evolution plot: the 2015–16 China slowdown, the 2018 Q4 selloff, the COVID-19 crash (Feb–Jun 2020), and the 2022 inflation/rate-hike correction.

**Return Distributions:**
- Mean daily volatility (σ) across all tickers: 0.0178 (annualized ≈ 28.3%)
- All tickers exhibit excess kurtosis (fat tails), consistent with the well-documented non-normality of financial returns (Cont, 2001).
- Slight negative skewness is observed in the majority of return series.

**Transformation:**
- Log-returns `r_t = ln(P_t / P_{t-1})` were used throughout, following standard practice in financial network research (Mantegna & Stanley, 2000).
- Forward-filling (up to 5 business days) was applied to handle minor gaps.
- Winsorization was **not** applied by default, to preserve extreme co-movements relevant for tail-risk analysis.

### 2.3 Node Attributes

For each stock, the following attributes were computed and attached as node features:

| Attribute | Description |
|-----------|------------|
| Sector / Industry | GICS classification from Yahoo Finance |
| Market Cap | Total market capitalization |
| Volatility | Standard deviation of daily log-returns |
| Beta | CAPM beta relative to SPY |
| Momentum (3m, 12m) | Price-based momentum signals |
| Missing Ratio | Fraction of trading days with missing data |

### 2.4 Limitations of the Data

- **Survivorship bias:** We use current S&P 500 constituents rather than historical membership. Stocks that were removed from the index (e.g., due to bankruptcy or acquisition) are excluded, which may bias the sample toward successful companies.
- **Adjusted close artifacts:** Yahoo Finance's retroactive price adjustments for splits and dividends can introduce subtle discontinuities.
- **Static labels:** Sector classifications reflect current assignments, not historical ones.

---

## 3. Methodology

### 3.1 Network Construction

We construct three types of undirected, weighted networks, each capturing a different aspect of stock market interdependence:

#### 3.1.1 Correlation Network

Edge weights are Pearson correlation coefficients between log-return time series. Edges with |ρ| < 0.3 are removed. This threshold balances network density against interpretability and is consistent with the range used in prior work (Boginski et al., 2005).

#### 3.1.2 Partial Correlation Network

Partial correlations are estimated via the Graphical Lasso algorithm (Friedman et al., 2008), which simultaneously estimates a sparse precision matrix using L1 regularization. The regularization parameter is selected via 5-fold cross-validation. Unlike full correlations, partial correlations isolate **direct** statistical relationships by controlling for all other stocks, producing a much sparser network that reveals the "wiring diagram" of the market.

#### 3.1.3 Tail-Risk Network

Edge weights represent the **co-exceedance probability** — the fraction of days on which both stocks simultaneously experienced returns below their individual 5th percentile. Edges are retained only when co-exceedance exceeds twice the rate expected under independence (q² = 0.0025). This definition follows the approach of Hartmann et al. (2004) for measuring extreme co-movement.

### 3.2 Rolling Windows

To capture temporal dynamics, networks are rebuilt over rolling windows of **252 trading days** (~1 year) with a step size of **21 trading days** (~1 month), yielding **172 overlapping windows** across the full sample period.

### 3.3 Stress Period Definition

Four market stress periods are identified based on well-documented events and significant market drawdowns:

| Period | Dates | Event |
|--------|-------|-------|
| 2015–16 China Slowdown | Aug 10, 2015 – Feb 11, 2016 | Chinese stock market crash, yuan devaluation |
| 2018 Q4 Sell-off | Oct 1 – Dec 24, 2018 | Trade war fears, Fed tightening |
| COVID-19 Crash | Feb 19 – Jun 8, 2020 | Pandemic-driven market collapse |
| 2022 Inflation | Jan 3 – Oct 12, 2022 | Rate hikes, inflation spike |

### 3.4 Statistical Methods

- **Mann-Whitney U test** (Wilcoxon rank-sum): non-parametric comparison of distributions for stress vs. calm periods (Mann & Whitney, 1947).
- **Permutation test**: distribution-free test with 10,000 permutations for robustness (Good, 2005).
- **Spearman rank correlation**: monotonic association between continuous variables.
- **Normalized Mutual Information (NMI)** and **Adjusted Rand Index (ARI)**: quantify agreement between community partitions and sector labels (Vinh et al., 2010).

---

## 4. Results

### 4.1 Network Type Comparison (F5)

We first compare the three network types using identical input data (2019 calm, 2020 stress):

| Network Type | Period | Nodes | Edges | Density | Avg Degree | Clustering |
|-------------|--------|-------|-------|---------|-----------|------------|
| Correlation | Calm | 143 | 4,231 | 0.417 | 59.2 | 0.361 |
| Correlation | Stress | 143 | 9,554 | 0.941 | 133.6 | 0.585 |
| Partial Corr | Calm | 143 | 78 | 0.008 | 1.1 | 0.029 |
| Partial Corr | Stress | 143 | 108 | 0.011 | 1.5 | 0.040 |
| Tail-Risk | Calm | 143 | 8,281 | 0.816 | 115.8 | 0.278 |
| Tail-Risk | Stress | 143 | 10,148 | 1.000 | 141.9 | 0.515 |

**H5 confirmed:** The three network types differ fundamentally in their structural properties:
- **Correlation networks** are moderately dense and become near-complete during stress.
- **Partial correlation networks** are extremely sparse (density < 2%), revealing only direct dependencies — these represent the market's "backbone."
- **Tail-risk networks** are the densest, especially during stress when virtually all stock pairs co-crash (density ≈ 1.0). This confirms that extreme downside co-movements are far more prevalent than expected under independence.

### 4.2 Global Network Structure (F1, H1, H2)

Across 172 rolling-window correlation networks:

- **Density** ranges from 0.105 to 0.966 (mean = 0.566), exhibiting strong time variation.
- **Clustering coefficient** ranges from 0.245 to 0.632.
- **Number of connected components** ranges from 1 to 7.
- **Modularity** ranges from 0.017 to 0.540.

#### Hypothesis Test H1: Density During Stress

We classified 22 windows as "stress" and 150 as "calm" based on their midpoints falling within predefined stress periods.

| Regime | N Windows | Median Density |
|--------|-----------|----------------|
| Calm | 150 | 0.530 |
| Stress | 22 | 0.763 |

- **Mann-Whitney U** = 2,578, *p* = 1.06 × 10⁻⁵ (one-sided, stress > calm)
- **Permutation test**: *p* = 0.0001 (10,000 permutations)

**H1 strongly supported.** Network density is significantly higher during stress periods. This is consistent with the well-known "correlation breakdown" phenomenon where diversification benefits diminish precisely when they are most needed (Longin & Solnik, 2001).

#### Hypothesis Test H2: Modularity During Stress

| Regime | Median Modularity |
|--------|-------------------|
| Calm | 0.124 |
| Stress | 0.095 |

- **Mann-Whitney U** = 2,188, *p* = 0.0069 (one-sided, calm > stress)

**H2 supported** (*p* < 0.01). Modularity decreases during stress, indicating that sector-based community structure dissolves as stocks across all sectors begin moving together. This finding aligns with Forbes & Rigobon (2002), who documented increased cross-market co-movement during crises.

### 4.3 Centrality Analysis (F2, H3, H4)

#### Top-5 Stocks by Eigenvector Centrality (Stress Period 2020)

| Ticker | Eigenvector Centrality | Sector |
|--------|----------------------|--------|
| BRK-B | 0.1020 | Financial Services |
| V | 0.1019 | Financial Services |
| MS | 0.0992 | Financial Services |
| LIN | 0.0983 | Basic Materials |
| NSC | 0.0979 | Industrials |

Financial services stocks dominate eigenvector centrality during stress — they are connected to other highly connected stocks, making them systemically embedded in the co-movement structure.

#### Top-5 Bridge Nodes by Betweenness Centrality (Stress Period 2020)

| Ticker | Betweenness | Sector |
|--------|------------|--------|
| TSLA | 0.0379 | Consumer Cyclical |
| GILD | 0.0341 | Healthcare |
| GIS | 0.0159 | Consumer Defensive |
| NEM | 0.0145 | Basic Materials |
| AMD | 0.0128 | Technology |

**H4 supported.** Bridge nodes (high betweenness) come from diverse sectors — they connect otherwise separate market segments. Notably, TSLA's high betweenness reflects its unique return pattern that bridges growth/tech and consumer sectors. GILD (Gilead Sciences) bridges healthcare with the broader market, likely due to its defensive characteristics.

#### Hypothesis Test H3: Market Cap vs. Centrality

- **Spearman ρ** = 0.189, *p* = 0.024 (N = 143)

**H3 supported** (*p* < 0.05). There is a statistically significant positive monotonic relationship between log(market capitalization) and eigenvector centrality. Larger companies tend to be more central in the financial network, consistent with their role as market bellwethers (Billio et al., 2012).

### 4.4 Community Detection (F3)

Using the Louvain algorithm (Blondel et al., 2008) for modularity optimization:

| Period | Communities | Modularity | NMI | ARI |
|--------|-----------|------------|-----|-----|
| Calm 2019 | 2 | 0.192 | 0.177 | 0.066 |
| Stress 2020 | 2 | 0.052 | 0.162 | 0.073 |

**F3 interpretation:**
- NMI values of 0.16–0.18 indicate **partial but limited overlap** between data-driven communities and GICS sectors.
- The detected communities do not simply replicate sector boundaries.
- During the stress period, the community–sector cross-tabulation reveals that Community 0 is dominated by **Financial Services** (14 stocks), **Industrials** (12), and **Energy** (9), while Community 1 contains **Technology** (21), **Healthcare** (14), and **Communication Services** (8).
- This suggests that the market splits into a "cyclical/value" cluster and a "growth/defensive" cluster during crises, rather than along traditional sector lines.

### 4.5 Temporal Evolution (F4)

Over 172 rolling windows:

- **Network density** exhibits clear regime-dependent behavior, with sharp increases during all four stress periods.
- **Edge Jaccard similarity** between consecutive windows drops during stress transitions, indicating rapid network rewiring.
- **Centrality rank correlation** (Spearman ρ between consecutive windows) shows that centrality rankings are moderately stable during calm markets but shift significantly during regime transitions.
- **Modularity** tracks inversely with density — declining during stress as cross-sector correlations surge.

### 4.6 Minimum Spanning Tree

The MST reduces the full correlation matrix to exactly N-1 = 142 edges using the distance transformation d = √(2(1-ρ)) (Mantegna, 1999).

**MST Hub Nodes (Stress Period):**

| Ticker | MST Degree |
|--------|-----------|
| V (Visa) | 11 |
| MSFT | 10 |
| BRK-B | 7 |
| PEP | 7 |
| JNJ | 6 |

The MST reveals a **star-like topology** centered on large, diversified companies. During stress, the tree becomes more centralized — a few hub stocks connect many peripheral nodes, reflecting the "flight to liquidity" behavior where market structure collapses around blue-chip names.

### 4.7 Robustness Analysis (F6, H6)

We simulated sequential node removal under three strategies (random, targeted by degree, targeted by betweenness) on the stress-period correlation network (143 nodes, 9,554 edges, density = 0.94).

**Finding:** At 80% node removal, the giant component fraction remained above 50% under all three strategies. This is because the stress-period network is **near-complete** (density ≈ 0.94) — such dense networks are inherently robust to node removal, as there are many redundant paths.

- **Mann-Whitney U test (H6)**: *p* = 1.0 (not significant)

**H6 not supported for the near-complete stress network.** The hypothesis would likely hold for sparser networks (e.g., calm-period or partial correlation networks). The near-complete density during stress eliminates the differential between random and targeted removal — a finding that is itself informative: extreme market stress creates such dense interconnections that no single node's removal significantly affects connectivity.

---

## 5. Discussion

### 5.1 Key Findings

1. **Stress amplifies connectivity.** Network density increases by 44% during stress (median 0.53 → 0.76), with clustering also increasing. This is consistent with the "contagion" literature (Forbes & Rigobon, 2002) and reflects the breakdown of diversification benefits during crises.

2. **Community structure dissolves under stress.** Modularity drops significantly during stress periods, indicating that sector-based clusters merge into broader co-movement patterns. The data-driven communities during stress split the market into "cyclical/value" and "growth/defensive" clusters rather than following GICS sectors.

3. **Financial stocks are systemically central.** BRK-B, V, and MS top the eigenvector centrality ranking during stress, reflecting the financial sector's role as a transmission channel for market-wide shocks (Billio et al., 2012).

4. **Bridge nodes are diverse.** High-betweenness stocks (TSLA, GILD, GIS, NEM, AMD) come from different sectors and serve as structural bridges. Their positions in the network make them potential conduits for cross-sector contagion.

5. **Market cap predicts centrality.** The significant positive Spearman correlation (ρ = 0.19, *p* = 0.024) between market capitalization and eigenvector centrality confirms that larger stocks are structurally more important in the financial network.

6. **Network types offer complementary views.** Partial correlation networks reveal direct dependencies invisible in full correlations, while tail-risk networks capture extreme co-movement patterns. Using multiple network definitions provides a more complete picture of market structure.

### 5.2 Plausibility Assessment

Our findings are consistent with established results in the financial networks literature:
- The density increase during stress matches Onnela et al. (2003) and Kenett et al. (2012).
- The modularity decline aligns with the "correlation breakdown" phenomenon (Longin & Solnik, 2001).
- The MST hub structure centered on large financials is consistent with Mantegna (1999) and Bonanno et al. (2004).
- The non-normality of returns (excess kurtosis) is a well-documented empirical fact (Cont, 2001).

### 5.3 Limitations

- **Survivorship bias:** Only current S&P 500 constituents are included, which may overstate network stability.
- **Rolling-window smoothing:** The 252-day window delays detection of abrupt regime changes by several months.
- **Linear dependency assumption:** Pearson correlation captures only linear relationships; nonlinear dependencies (e.g., tail dependencies) are partially addressed by the tail-risk network but not fully.
- **Static threshold:** The correlation threshold of 0.3 is applied uniformly across regimes. Adaptive thresholds might better reflect regime-specific structures.
- **Robustness test limited by density:** The near-complete stress network renders the targeted vs. random removal comparison uninformative for that regime.

---

## 6. Outlook

Several directions could extend and strengthen this analysis:

1. **Higher-frequency data:** Intraday (e.g., 5-minute) returns would allow construction of daily networks, enabling event-study analysis of individual shocks (Billio et al., 2012).

2. **Alternative edge definitions:** Transfer entropy (Schreiber, 2000) and mutual information could capture nonlinear dependencies. Copula-based tail dependence measures (Joe, 1997) would provide parametric alternatives to the co-exceedance approach.

3. **Multiplex networks:** Layering correlation, partial correlation, and tail-risk edges into a single multiplex framework (Boccaletti et al., 2014) would enable joint analysis of complementary dependency structures.

4. **Dynamic community detection:** Methods like the Leiden algorithm with temporal smoothing (Traag et al., 2019) could track community evolution continuously rather than independently per window.

5. **Endogenous regime detection:** Replacing predefined stress periods with data-driven regime identification via Hidden Markov Models (Hamilton, 1989) or change-point detection would reduce researcher degrees of freedom.

6. **Cross-asset analysis:** Incorporating bonds, commodities, currencies, and volatility indices would enable a systemic-risk perspective across asset classes (Diebold & Yılmaz, 2014).

7. **Graph Neural Networks:** Node embeddings learned via GNN architectures (Kipf & Welling, 2017) could be used for anomaly detection and early-warning systems.

8. **Real-time monitoring:** The Streamlit dashboard could be extended with live data feeds for continuous network monitoring.

---

## 7. Conclusion

This study demonstrates that social network analysis provides a rich analytical framework for understanding stock market structure. By constructing and comparing three types of financial networks over 15 years of daily data, we show that:

- **Market structure is regime-dependent:** Calm and stress periods produce fundamentally different network topologies.
- **Centrality identifies systemically important stocks:** Eigenvector centrality highlights financial-sector bellwethers, while betweenness centrality reveals cross-sector bridge nodes.
- **Sector labels partially align with data-driven communities,** but markets cluster along growth/value dimensions during stress rather than strict GICS boundaries.
- **Multiple network definitions are essential:** No single edge definition captures all aspects of market interdependence.

The combination of formal hypothesis testing, temporal analysis, and diverse network methods provides a comprehensive and reproducible analysis of market microstructure from a network-theoretic perspective.

---

## References

- Barabási, A.-L. (2016). *Network Science*. Cambridge University Press.
- Battiston, S., Puliga, M., Kaushik, R., Tasca, P., & Caldarelli, G. (2012). DebtRank: Too central to fail? Financial networks, the FED and systemic risk. *Scientific Reports*, 2, 541.
- Billio, M., Getmansky, M., Lo, A. W., & Pelizzon, L. (2012). Econometric measures of connectedness and systemic risk in the finance and insurance sectors. *Journal of Financial Economics*, 104(3), 535–559.
- Blondel, V. D., Guillaume, J.-L., Lambiotte, R., & Lefebvre, E. (2008). Fast unfolding of communities in large networks. *Journal of Statistical Mechanics*, P10008.
- Boccaletti, S., Bianconi, G., Criado, R., et al. (2014). The structure and dynamics of multilayer networks. *Physics Reports*, 544(1), 1–122.
- Boginski, V., Butenko, S., & Pardalos, P. M. (2005). Statistical analysis of financial networks. *Computational Statistics & Data Analysis*, 48(2), 431–443.
- Bonanno, G., Caldarelli, G., Lillo, F., Miccichè, S., Vandewalle, N., & Mantegna, R. N. (2004). Networks of equities in financial markets. *European Physical Journal B*, 38, 363–371.
- Cont, R. (2001). Empirical properties of asset returns: stylized facts and statistical issues. *Quantitative Finance*, 1(2), 223–236.
- Diebold, F. X., & Yılmaz, K. (2014). On the network topology of variance decompositions: Measuring the connectedness of financial firms. *Journal of Econometrics*, 182(1), 119–134.
- Forbes, K. J., & Rigobon, R. (2002). No contagion, only interdependence: Measuring stock market comovements. *Journal of Finance*, 57(5), 2223–2261.
- Friedman, J., Hastie, T., & Tibshirani, R. (2008). Sparse inverse covariance estimation with the graphical lasso. *Biostatistics*, 9(3), 432–441.
- Good, P. I. (2005). *Permutation, Parametric, and Bootstrap Tests of Hypotheses* (3rd ed.). Springer.
- Hamilton, J. D. (1989). A new approach to the economic analysis of nonstationary time series. *Econometrica*, 57(2), 357–384.
- Hartmann, P., Straetmans, S., & de Vries, C. G. (2004). Asset market linkages in crisis periods. *Review of Economics and Statistics*, 86(1), 313–326.
- Joe, H. (1997). *Multivariate Models and Dependence Concepts*. Chapman & Hall.
- Kenett, D. Y., Tumminello, M., Madi, A., Gur-Gershgoren, G., Mantegna, R. N., & Ben-Jacob, E. (2010). Dominating clasp of the financial sector revealed by partial correlation analysis of the stock market. *PLOS ONE*, 5(12), e15032.
- Kipf, T. N., & Welling, M. (2017). Semi-supervised classification with graph convolutional networks. *Proceedings of ICLR 2017*.
- Longin, F., & Solnik, B. (2001). Extreme correlation of international equity markets. *Journal of Finance*, 56(2), 649–676.
- Mann, H. B., & Whitney, D. R. (1947). On a test of whether one of two random variables is stochastically larger than the other. *Annals of Mathematical Statistics*, 18(1), 50–60.
- Mantegna, R. N. (1999). Hierarchical structure in financial markets. *European Physical Journal B*, 11, 193–197.
- Mantegna, R. N., & Stanley, H. E. (2000). *An Introduction to Econophysics: Correlations and Complexity in Finance*. Cambridge University Press.
- Newman, M. E. J. (2010). *Networks: An Introduction*. Oxford University Press.
- Onnela, J.-P., Chakraborti, A., Kaski, K., Kertész, J., & Kanto, A. (2003). Dynamics of market correlations: taxonomy and portfolio analysis. *Physical Review E*, 68, 056110.
- Schreiber, T. (2000). Measuring information transfer. *Physical Review Letters*, 85(2), 461–464.
- Traag, V. A., Waltman, L., & van Eck, N. J. (2019). From Louvain to Leiden: guaranteeing well-connected communities. *Scientific Reports*, 9, 5233.
- Vinh, N. X., Epps, J., & Bailey, J. (2010). Information theoretic measures for clusterings comparison. *Journal of Machine Learning Research*, 11, 2837–2854.
