
"""Independent tests of monthly backtesting calculations."""

import pandas as pd
import pytest

from graphfolio.backtest import (
    run_monthly_backtest,
    traded_fraction,
)


def test_backtest_against_manual_calculation():
    """Verify portfolio growth, timing, drift, and turnover."""

    # Synthetic trading dates including a 2017 warm-up.
    dates = pd.bdate_range(
        "2017-01-02",
        "2018-03-30",
    )

    returns = pd.DataFrame(
        0.0,
        index=dates,
        columns=["AAA", "BBB"],
    )

    # This happens on the first execution date.
    # It must NOT appear in the portfolio returns.
    returns.loc["2018-02-01", "AAA"] = 0.80

    # Known holding-period returns.
    returns.loc["2018-02-02", "AAA"] = 0.10
    returns.loc["2018-02-05", "BBB"] = 0.10
    returns.loc["2018-03-01", "AAA"] = 0.20
    returns.loc["2018-03-02", "BBB"] = 0.20

    observed_formations = []

    def equal_weights(history, formation_date):
        # The strategy must never receive future data.
        assert history.index.max() <= formation_date

        observed_formations.append(formation_date)

        return pd.Series(
            0.5,
            index=history.columns,
        )

    results, log = run_monthly_backtest(
        returns,
        equal_weights,
    )

    # January and February formations.
    assert len(log) == 2
    assert len(observed_formations) == 2

    # First execution is February 1 close.
    assert log["execution_date"].iloc[0] == pd.Timestamp(
        "2018-02-01"
    )

    # No return on the initial execution date.
    assert pd.Timestamp("2018-02-01") not in results.index

    # Verify individual daily portfolio returns.
    daily = results["portfolio_return"]

    assert daily.loc["2018-02-02"] == pytest.approx(0.05)

    assert daily.loc["2018-02-05"] == pytest.approx(
        1.10 / 1.05 - 1
    )

    assert daily.loc["2018-03-01"] == pytest.approx(0.10)
    assert daily.loc["2018-03-02"] == pytest.approx(0.10)

    # Independently calculated final portfolio value.
    assert results["portfolio_value"].iloc[-1] == pytest.approx(
        1.331
    )

    # Initial investment buys 100% of NAV.
    assert log["traded_fraction"].iloc[0] == pytest.approx(
        1.0
    )

    # Before second rebalance, weights are 6/11 and 5/11.
    # The target is 1/2 in each stock.
    # Total traded fraction = 1/11.
    assert log["traded_fraction"].iloc[1] == pytest.approx(
        1 / 11
    )

    assert log["one_way_turnover"].iloc[1] == pytest.approx(
        1 / 22
    )


def test_turnover_includes_removed_and_added_stocks():
    """Verify turnover when portfolio membership changes."""

    previous = pd.Series({
        "AAA": 0.6,
        "BBB": 0.4,
    })

    target = pd.Series({
        "AAA": 0.5,
        "CCC": 0.5,
    })

    # AAA: 0.1 sold
    # BBB: 0.4 sold
    # CCC: 0.5 bought
    # Total traded = 1.0
    assert traded_fraction(previous, target) == pytest.approx(
        1.0
    )
