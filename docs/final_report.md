# Financial Network Structure and Portfolio Diversification

## Research Objective

This study investigates whether correlation-network centrality and spectral clustering can improve stock portfolio diversification relative to equal weighting and a passive market benchmark.

Three portfolio-construction strategies were examined:

- **Equal weighting (A):** Assign equal capital to every eligible stock.
- **Inverse node strength (B):** Allocate capital inversely to a stock's weighted connectivity within a positive-correlation network.
- **Spectral clustering (C):** Identify groups of stocks using spectral clustering and allocate capital equally across the resulting clusters.

A sector-matched control was subsequently introduced to examine whether Strategy B's behavior could be explained by its sector allocations.

## Data and Experimental Design

The dataset contains historical adjusted closing prices from 2017 through 2025 for a retrospectively selected universe of 220 US stocks spanning 11 sectors. The initial eligible data had 211 stocks, increasing to 213 by the final formation date. Correlation calculations used a rolling window of 252 daily returns. Portfolios were formed at 95 monthly dates between January 2018 and November 2025. The simulated return period ran from February 2, 2018, through December 31, 2025. Portfolio execution was modeled at the next trading day's close, with holdings allowed to drift between rebalances. An illustrative transaction cost of 10 basis points per dollar traded was used for the primary net-performance comparison. The original research phases were development (2018–2020), validation (2021), and evaluation (2022–2025).

## Principal Results

| Portfolio             | Annualized return | Volatility | Sharpe ratio | Max drawdown |
| --------------------- | ----------------: | ---------: | -----------: | -----------: |
| Equal weight          |            12.44% |     19.04% |        0.712 |      −37.93% |
| Inverse node strength |            12.68% |     17.15% |        0.782 |      −31.55% |
| Spectral clustering   |            11.33% |     18.19% |        0.682 |      −37.59% |
| SPY                   |            13.63% |     19.54% |        0.752 |      −33.72% |

These results use a zero risk-free rate for the Sharpe ratio.

Over the full historical period, inverse node strength produced the lowest realized volatility and maximum drawdown among the original three portfolio strategies and SPY. SPY achieved the highest cumulative and annualized returns.

However, the inverse-centrality strategy did not maintain its return advantage across the original research periods. It outperformed equal weighting during 2018–2020 but underperformed during 2021 and 2022–2025.

## Sector Exposures and Robustness

Across 95 monthly formations, the inverse-centrality strategy systematically overweighted Health Care and Consumer Staples while underweighting Financials, Real Estate, Industrials, and Information Technology relative to equal weighting. The average one-way difference in sector allocations was 20.54 percentage points. A sector-matched control reproduced the network portfolio's sector targets while distributing capital equally among stocks within each sector. Over the full sample, the network portfolio produced a 156.65% cumulative return, compared with 155.06% for the sector-matched control. Its annualized volatility was 17.15%, compared with 18.04% for the control. During 2022–2025, the sector-matched control slightly exceeded the network portfolio in cumulative return and Sharpe ratio, while the network portfolio retained somewhat lower volatility. These observations suggest that sector allocation may account for an important part of the network strategy's behavior, although the experiment does not establish causal attribution.

## Limitations

The investment universe was selected retrospectively, creating survivorship and selection-bias concerns. Seven candidate ticker histories were unavailable from the data provider, and historical sector classifications may not fully reflect point-in-time information. Transaction costs are simplified proportional assumptions and do not model security-specific spreads, market impact, or taxes. Backtesting tests validate selected arithmetic and execution properties but do not establish that all modeling assumptions are realistic.

The 2022–2025 evaluation period was inspected during development of the analysis and should no longer be described as a genuinely unseen holdout. The sector-matched experiment was likewise introduced after examining earlier results. No statistical significance test has yet established whether the observed differences are distinguishable from sampling variability.

## Preliminary Conclusion

Correlation-network centrality was associated with lower portfolio volatility and reduced historical drawdowns in this simulation. However, its return advantage was not stable across time, and its allocation decisions introduced substantial sector tilts. Spectral clustering identified interpretable groups of correlated stocks but did not improve portfolio performance under the equal-cluster-weighting rule tested. The results support further investigation of financial-network methods as diversification and risk-analysis tools, rather than demonstrating consistent superiority over simpler investment strategies.
