# Research methodology

## Objective

Compare equal-weight and graph-based portfolio construction methods using historical stock returns, network analysis, and out-of-sample backtesting.

## Dataset

- Historical adjusted stock closing prices: 2017–2025.
- Initial universe: 220 US stocks across 11 sectors.
- Seven tickers were unavailable from the data provider; two had partial histories.
- Eligible stocks on January 31, 2018: 211.
- Eligibility is recalculated using information available at each historical formation date.

## Correlation network

- Lookback window: 252 historical daily returns.
- Dependence measure: Pearson correlation.
- Exploratory graph threshold: 0.30.
- Nodes represent stocks; edges represent positive correlations meeting the threshold.
- Edge weights are the corresponding correlation coefficients.
- Isolated stocks remain in the investment universe.

## Portfolio construction

**Strategy A — Equal weight**

Each eligible stock receives weight \(1/N\).

**Strategy B — Inverse node strength**

Node strength is the sum of incident edge weights. Portfolio weights are proportional to \(1/(1+s_i)\), normalized to sum to one.

## Preliminary results — January 31, 2018

- Eligible stocks: 211.
- Network edges: 2,065.
- Isolated stocks: 8.
- Effective number of holdings: 211 for Strategy A; 99.29 for Strategy B.
- Combined weight of the ten largest holdings: 4.74% for Strategy A; 21.14% for Strategy B.
- Strategy B exhibits substantial sector tilts relative to Strategy A.

These results describe portfolio construction at one historical date. They do not establish investment performance.

## Research limitations

The stock universe was selected retrospectively, creating potential survivorship and selection bias. Historical sector classifications and unavailable price histories may introduce additional limitations. The correlation threshold has not been established as optimal. Brokerage costs, turnover, portfolio returns, and risk-adjusted performance have not yet been evaluated.

## Planned evaluation

- 2017: historical warm-up.
- 2018–2020: strategy development.
- 2021: validation.
- 2022–2025: held-out evaluation.

Portfolio weights will be reconstructed at monthly rebalancing dates using past information only. Strategies will be evaluated on matching eligible universes, with trading costs and risk measurements included.