
"""Define the stock universe used in Graphfolio."""


STOCKS_BY_SECTOR = {
    "Information Technology": [
        "AAPL", "MSFT", "NVDA", "AVGO", "ORCL",
        "CSCO", "IBM", "INTC", "QCOM", "TXN",
        "ADBE", "CRM", "ACN", "AMAT", "LRCX",
        "KLAC", "MU", "ADI", "MCHP", "HPQ",
    ],

    "Financials": [
        "JPM", "BAC", "WFC", "C", "GS",
        "MS", "BLK", "SCHW", "USB", "PNC",
        "BK", "STT", "TFC", "COF", "AXP",
        "ALL", "MET", "PRU", "AFL", "CME",
    ],

    "Health Care": [
        "JNJ", "MRK", "PFE", "ABBV", "ABT",
        "BMY", "AMGN", "GILD", "TMO", "MDT",
        "DHR", "SYK", "BDX", "BSX", "CI",
        "CVS", "HCA", "HUM", "ZTS", "REGN",
    ],

    "Energy": [
        "XOM", "CVX", "COP", "SLB", "EOG",
        "OXY", "MPC", "VLO", "PSX", "HAL",
        "HP", "KMI", "WMB", "OKE", "DVN",
        "FANG", "APA", "EQT", "TRGP", "NOV",
    ],

    "Industrials": [
        "CAT", "DE", "HON", "UPS", "MMM",
        "UNP", "LMT", "GD", "EMR", "ITW",
        "ETN", "PH", "BA", "NOC", "CSX",
        "NSC", "FAST", "URI", "WM", "RSG",
    ],

    "Consumer Staples": [
        "PG", "KO", "PEP", "WMT", "COST",
        "CL", "KMB", "GIS", "KR", "SYY",
        "MDLZ", "KHC", "STZ", "TAP", "HSY",
        "CPB", "CLX", "CHD", "CAG", "TSN",
    ],

    "Consumer Discretionary": [
        "AMZN", "HD", "MCD", "NKE", "LOW",
        "SBUX", "TJX", "BKNG", "MAR", "CMG",
        "ORLY", "AZO", "ROST", "DHI", "LEN",
        "EBAY", "YUM", "BBY", "GPC", "DG",
    ],

    "Communication Services": [
        "VZ", "T", "GOOGL", "DIS", "CMCSA",
        "META", "NFLX", "TMUS", "CHTR", "EA",
        "TTWO", "OMC", "IPG", "LYV", "NWSA",
        "MTCH", "IAC", "SIRI", "FOXA", "PINS",
    ],

    "Materials": [
        "ECL", "SHW", "APD", "NUE", "FCX",
        "ALB", "NEM", "PPG", "IP", "PKG",
        "AVY", "CF", "MOS", "FMC", "BALL",
        "STLD", "MLM", "VMC", "RPM", "IFF",
    ],

    "Utilities": [
        "NEE", "DUK", "SO", "AEP", "XEL",
        "EXC", "D", "ETR", "SRE", "PEG",
        "ED", "WEC", "AEE", "CMS", "CNP",
        "DTE", "LNT", "PPL", "AES", "NI",
    ],

    "Real Estate": [
        "AMT", "PLD", "SPG", "PSA", "O",
        "EQIX", "WELL", "DLR", "VTR", "EQR",
        "AVB", "ESS", "MAA", "UDR", "ARE",
        "BXP", "KIM", "REG", "FRT", "HST",
    ],
}



def get_all_tickers():
    all_tickers = []

    for tickers in STOCKS_BY_SECTOR.values():
        all_tickers.extend(tickers)

    return all_tickers


def validate_universe(expected_per_sector: int) -> None:
    """Validate sector counts and check for duplicate stock symbols."""

    if len(STOCKS_BY_SECTOR) != 11:
        raise ValueError("Expected exactly 11 sectors.")

    for sector, tickers in STOCKS_BY_SECTOR.items():
        if len(tickers) != expected_per_sector:
            raise ValueError(
                f"{sector} has {len(tickers)} stocks."
            )

    all_tickers = get_all_tickers()

    if len(all_tickers) != len(set(all_tickers)):
        raise ValueError("Duplicate ticker symbols detected.")
