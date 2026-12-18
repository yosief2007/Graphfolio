
"""Tests for Graphfolio portfolio allocation strategies."""

import pandas as pd
import pytest

from graphfolio.strategies import (
    equal_weight,
    inverse_strength_weight,
)

from graphfolio.strategies import (
    equal_weight,
    inverse_strength_weight,
    equal_cluster_weight,
)

def test_equal_weight():
    """Three stocks should each receive one-third."""

    weights = equal_weight(["AAPL", "MSFT", "JPM"])

    assert len(weights) == 3
    assert weights.sum() == pytest.approx(1.0)

    for ticker in weights.index:
        assert weights[ticker] == pytest.approx(1 / 3)


def test_inverse_strength_weight():
    """Check inverse-strength weights against known mathematics."""

    strength = pd.Series({
        "A": 0.0,
        "B": 1.0,
        "C": 3.0,
    })

    weights = inverse_strength_weight(strength)

    # Raw scores are 1, 1/2, 1/4.
    # Their sum is 7/4.
    # Normalized weights are 4/7, 2/7, 1/7.

    assert weights["A"] == pytest.approx(4 / 7)
    assert weights["B"] == pytest.approx(2 / 7)
    assert weights["C"] == pytest.approx(1 / 7)

    assert weights.sum() == pytest.approx(1.0)


def test_equal_weight_rejects_empty_list():
    """Cannot allocate capital without stocks."""

    with pytest.raises(ValueError):
        equal_weight([])


def test_equal_weight_rejects_duplicates():
    """Duplicate tickers should not receive extra allocations."""

    with pytest.raises(ValueError):
        equal_weight(["AAPL", "AAPL"])


def test_inverse_strength_rejects_negative_values():
    """Node strengths cannot be negative."""

    strength = pd.Series({
        "A": 1.0,
        "B": -2.0,
    })

    with pytest.raises(ValueError):
        inverse_strength_weight(strength)


def test_inverse_strength_rejects_missing_values():
    """Missing strength values cannot enter portfolio weights."""

    strength = pd.Series({
        "A": 1.0,
        "B": float("nan"),
    })

    with pytest.raises(ValueError):
        inverse_strength_weight(strength)


def test_equal_cluster_weight():
    """Each cluster should receive half the portfolio."""

    clusters = pd.Series({
        "A": 1,
        "B": 1,
        "C": 2,
        "D": 2,
        "E": 2,
    })

    weights = equal_cluster_weight(clusters)

    # Cluster 1 has two stocks.
    assert weights["A"] == pytest.approx(0.25)
    assert weights["B"] == pytest.approx(0.25)

    # Cluster 2 has three stocks.
    assert weights["C"] == pytest.approx(1 / 6)
    assert weights["D"] == pytest.approx(1 / 6)
    assert weights["E"] == pytest.approx(1 / 6)

    # Each cluster receives 50%.
    assert weights[clusters == 1].sum() == pytest.approx(0.5)
    assert weights[clusters == 2].sum() == pytest.approx(0.5)

    # The entire portfolio receives 100%.
    assert weights.sum() == pytest.approx(1.0)
