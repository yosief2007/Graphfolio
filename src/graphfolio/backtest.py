
"""Reusable monthly portfolio backtesting engine."""

import numpy as np
import pandas as pd

from graphfolio.eligibility import get_eligible_tickers


# =====================================================
# CALCULATE PORTFOLIO TRADING ACTIVITY
# =====================================================

def traded_fraction(
    previous_weights: pd.Series | None,
    target_weights: pd.Series,
) -> float:
    """Calculate total traded notional as a fraction of NAV."""

    # Initial investment: buy the entire portfolio.
    if previous_weights is None:
        return float(target_weights.abs().sum())

    # Include stocks entering and leaving the portfolio.
    all_tickers = previous_weights.index.union(
        target_weights.index
    )

    previous = previous_weights.reindex(
        all_tickers,
        fill_value=0.0,
    )

    target = target_weights.reindex(
        all_tickers,
        fill_value=0.0,
    )

    # Sum the absolute change in every stock allocation.
    traded = (target - previous).abs().sum()

    return float(traded)


# =====================================================
# MONTHLY BACKTESTING ENGINE
# =====================================================

def run_monthly_backtest(
    returns: pd.DataFrame,
    weight_function,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate monthly rebalancing with next-close execution."""

    if returns.empty or not returns.index.is_monotonic_increasing:
        raise ValueError("Returns must have sorted trading dates.")

    if not returns.index.is_unique:
        raise ValueError("Duplicate trading dates.")

    dates = returns.index

    # -------------------------------------------------
    # 1. RESEARCH PERIOD
    # -------------------------------------------------

    research_dates = dates[
        (dates >= "2018-01-01")
        & (dates <= "2025-12-31")
    ]

    if research_dates.empty:
        raise ValueError("No trading dates in research period.")

    # Final available trading day of each month.
    month_ends = (
        pd.Series(research_dates, index=research_dates)
        .groupby(research_dates.to_period("M"))
        .max()
    )

    # Exclude final month as a formation date.
    formation_dates = month_ends.iloc[:-1]

    daily_results = {}
    formation_log = []

    # Holdings immediately before each new rebalance.
    previous_end_weights = None

    # -------------------------------------------------
    # 2. LOOP THROUGH MONTHLY FORMATION DATES
    # -------------------------------------------------

    for i, formation_date in enumerate(formation_dates):

        # Select stocks with sufficient historical data.
        eligible = get_eligible_tickers(
            returns,
            as_of=formation_date.strftime("%Y-%m-%d"),
            lookback_days=252,
        )

        if not eligible:
            raise ValueError(
                f"No eligible stocks on {formation_date.date()}."
            )

        # Give the strategy only historical observations.
        history = returns.loc[
            :formation_date,
            eligible,
        ]

        # Calculate target portfolio weights.
        weights = weight_function(
            history,
            formation_date,
        )

        # -------------------------------------------------
        # 3. VALIDATE TARGET PORTFOLIO
        # -------------------------------------------------

        if not weights.index.is_unique:
            raise ValueError("Duplicate stocks in weights.")

        if set(weights.index) != set(eligible):
            raise ValueError("Portfolio universe mismatch.")

        weights = weights.reindex(eligible).astype(float)

        if not np.isfinite(weights.to_numpy()).all():
            raise ValueError("Non-finite portfolio weights.")

        if (weights < 0).any():
            raise ValueError("Negative portfolio weights.")

        if not np.isclose(weights.sum(), 1.0):
            raise ValueError(
                "Portfolio weights must sum to 1."
            )

        # -------------------------------------------------
        # 4. CALCULATE TURNOVER
        # -------------------------------------------------

        traded = traded_fraction(
            previous_end_weights,
            weights,
        )

        # Initial purchase is not a rebalancing event.
        one_way_turnover = (
            traded / 2.0
            if i > 0
            else np.nan
        )

        # -------------------------------------------------
        # 5. DETERMINE EXECUTION DATE
        # -------------------------------------------------

        execution_pos = dates.searchsorted(
            formation_date,
            side="right",
        )

        if execution_pos >= len(dates):
            raise ValueError("Missing execution date.")

        execution_date = dates[execution_pos]

        # -------------------------------------------------
        # 6. DETERMINE HOLDING PERIOD
        # -------------------------------------------------

        if i + 1 < len(formation_dates):

            next_formation = formation_dates.iloc[i + 1]

            next_execution_pos = dates.searchsorted(
                next_formation,
                side="right",
            )

            if next_execution_pos >= len(dates):
                raise ValueError("Missing next execution date.")

            end_date = dates[next_execution_pos]

        else:
            end_date = research_dates[-1]

        # Include returns after the current execution
        # through the next execution close.
        period = returns.loc[
            (dates > execution_date)
            & (dates <= end_date),
            eligible,
        ]

        if period.empty or period.isna().any().any():
            raise ValueError(
                f"Invalid holding period: {formation_date.date()}"
            )

        # -------------------------------------------------
        # 7. SIMULATE DAILY INVESTMENT RETURNS
        # -------------------------------------------------

        # Each position starts with its target allocation.
        holdings = weights.copy()

        for day, day_returns in period.iterrows():

            previous_value = holdings.sum()

            # Individual stock positions appreciate
            # or depreciate according to daily returns.
            holdings = holdings * (1.0 + day_returns)

            new_value = holdings.sum()

            # Daily portfolio return.
            portfolio_return = (
                new_value / previous_value - 1.0
            )

            daily_results[day] = portfolio_return

        # -------------------------------------------------
        # 8. SAVE DRIFTED WEIGHTS FOR NEXT REBALANCE
        # -------------------------------------------------

        # After market movements, stock weights have
        # drifted away from their original targets.
        #
        # These are the weights just before the next
        # rebalance at the following execution close.

        previous_end_weights = (
            holdings / holdings.sum()
        )

        # -------------------------------------------------
        # 9. SAVE MONTHLY FORMATION INFORMATION
        # -------------------------------------------------

        formation_log.append({
            "formation_date": formation_date,
            "execution_date": execution_date,
            "eligible_stocks": len(eligible),
            "traded_fraction": traded,
            "one_way_turnover": one_way_turnover,
        })

    # -------------------------------------------------
    # 10. COMBINE DAILY RETURNS
    # -------------------------------------------------

    portfolio_returns = pd.Series(
        daily_results,
        name="portfolio_return",
    ).sort_index()

    # Compound daily returns into portfolio growth.
    portfolio_value = (
        1.0 + portfolio_returns
    ).cumprod()

    results = pd.DataFrame({
        "portfolio_return": portfolio_returns,
        "portfolio_value": portfolio_value,
    })

    log = pd.DataFrame(formation_log)

    return results, log
