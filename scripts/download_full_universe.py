
"""Download and validate historical prices for 220 stock candidates."""

from pathlib import Path
from time import sleep

import pandas as pd

from graphfolio.data import download_prices
from graphfolio.universe import (
    STOCKS_BY_SECTOR,
    get_all_tickers,
    validate_universe,
)


START_DATE = "2017-01-01"
END_DATE = "2026-01-01"
BATCH_SIZE = 20


def main():
    """Download stock prices and produce a data-quality report."""

    validate_universe(20)
    tickers = get_all_tickers()

    batches = []
    total_batches = len(tickers) // BATCH_SIZE

    for start_index in range(0, len(tickers), BATCH_SIZE):
        batch = tickers[start_index:start_index + BATCH_SIZE]
        batch_number = start_index // BATCH_SIZE + 1

        print(
            f"Downloading batch {batch_number}/{total_batches}...",
            flush=True,
        )

        try:
            batch_prices = download_prices(
                batch, START_DATE, END_DATE
            )
        except Exception as error:
            print(f"Batch {batch_number} failed: {error}")
            batch_prices = pd.DataFrame(columns=batch, dtype=float)

        batches.append(batch_prices)

        if batch_number < total_batches:
            sleep(2)

    # Combine downloaded batches into one table.
    prices = pd.concat(batches, axis=1)
    prices = prices.sort_index()
    prices = prices.reindex(columns=tickers)

    if prices.empty:
        raise RuntimeError("No historical prices were downloaded.")

    # Build a quality report for every company.
    sector_lookup = {
        ticker: sector
        for sector, members in STOCKS_BY_SECTOR.items()
        for ticker in members
    }

    report = pd.DataFrame({
        "Ticker": tickers,
        "Sector": [sector_lookup[t] for t in tickers],
        "Available Days": [prices[t].count() for t in tickers],
        "Missing Days": [prices[t].isna().sum() for t in tickers],
        "First Date": [prices[t].first_valid_index() for t in tickers],
        "Last Date": [prices[t].last_valid_index() for t in tickers],
    })

    report["Coverage %"] = (
        report["Available Days"] / len(prices) * 100
    ).round(2)

    # Save prices and data-quality report.
    price_path = Path(
        "data/raw/adjusted_close_220_candidates_2017_2025.csv"
    )
    report_path = Path(
        "data/processed/coverage_220_candidates.csv"
    )

    price_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    prices.columns.name = None
    prices.to_csv(price_path, index_label="Date")
    report.to_csv(report_path, index=False)

    print("\nDownload summary")
    print("Trading days:", len(prices))
    print("Requested companies:", len(tickers))
    print("Companies with data:", (report["Available Days"] > 0).sum())
    print("Complete histories:", (report["Missing Days"] == 0).sum())

    print("\nCompanies with missing observations:")
    print(report[report["Missing Days"] > 0].to_string(index=False))

    print("\nSaved prices to:", price_path)
    print("Saved quality report to:", report_path)


if __name__ == "__main__":
    main()

