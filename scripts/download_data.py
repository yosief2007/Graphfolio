
"""Download and save Graphfolio's historical stock prices."""

from pathlib import Path

from graphfolio.universe import get_all_tickers
from graphfolio.data import download_prices


START_DATE = "2017-01-01"
END_DATE = "2026-01-01"

tickers = get_all_tickers()

print(f"Downloading {len(tickers)} stocks...", flush=True)

prices = download_prices(tickers, START_DATE, END_DATE)

print(f"Trading days: {len(prices)}")
print(f"Companies: {len(prices.columns)}")

missing_stocks = prices.columns[prices.isna().all()].tolist()

if missing_stocks:
    raise RuntimeError(f"No data for: {missing_stocks}")

output_path = Path("data/raw/adjusted_close_2017_2025.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)

prices.columns.name = None
prices.to_csv(output_path, index_label="Date")

print(f"Saved data to: {output_path}")

print("\nFirst five rows:")
print(prices.head())

print("\nMissing observations per stock:")
print(prices.isna().sum())
