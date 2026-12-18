
"""Check transaction-cost deductions against saved trading logs."""

import numpy as np
import pandas as pd
import pytest

from pathlib import Path


DATA_DIR = Path("data/processed")
COST_RATE = 10 / 10_000


@pytest.mark.parametrize("strategy", ["A", "B", "C"])
def test_transaction_costs_match_trading_logs(strategy):
    """Verify each daily net return includes the correct cost."""

    gross = pd.read_csv(
        DATA_DIR / "backtest_three_strategies_gross_daily.csv",
        index_col=0,
        parse_dates=True,
    )[strategy]

    net = pd.read_csv(
        DATA_DIR / "backtest_three_strategies_net_10bps_daily.csv",
        index_col=0,
        parse_dates=True,
    )[strategy]

    log = pd.read_csv(
        DATA_DIR / f"backtest_strategy_{strategy}_formations.csv",
        parse_dates=["execution_date"],
    )

    assert gross.index.equals(net.index)
    assert len(log) == 95

    # Expected daily multiplicative cost factors.
    expected = pd.Series(1.0, index=gross.index)

    for i, row in log.iterrows():
        execution = row["execution_date"]
        traded = row["traded_fraction"]

        assert np.isfinite(traded)
        assert traded >= 0

        # Initial purchase occurs before the first return.
        if i == 0 and execution < gross.index[0]:
            charge_date = gross.index[0]
        else:
            charge_date = execution

        assert charge_date in expected.index

        cost = COST_RATE * traded
        assert 0 <= cost < 1

        expected.loc[charge_date] *= (1.0 - cost)

    # Net wealth growth divided by gross wealth growth
    # should equal the corresponding trading-cost factor.
    observed = (1.0 + net) / (1.0 + gross)

    assert np.allclose(
        observed.to_numpy(),
        expected.to_numpy(),
        rtol=1e-10,
        atol=1e-12,
    )

    # Net ending wealth should not exceed gross wealth.
    gross_wealth = (1.0 + gross).prod()
    net_wealth = (1.0 + net).prod()

    assert net_wealth <= gross_wealth
