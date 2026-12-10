"""Price loading: a CSV file or, if none is given, Yahoo Finance through yfinance."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

PRICE_COLUMNS = ("adj close", "adj_close", "close", "price")


def load_prices(csv: Path | None = None, ticker: str | None = None, years: float = 5) -> pd.Series:
    if csv is not None:
        prices = _from_csv(Path(csv))
    elif ticker:
        prices = _from_yahoo(ticker, years)
    else:
        raise ValueError("give a CSV file (--csv) or a ticker (--ticker)")

    prices = prices.dropna().astype(float).sort_index()
    prices = prices[~prices.index.duplicated(keep="last")]
    if (prices <= 0).any():
        raise ValueError("prices must be strictly positive")
    return prices


def _from_csv(path: Path) -> pd.Series:
    frame = pd.read_csv(path)
    date_col = next((c for c in frame.columns if c.strip().lower() in ("date", "datetime")),
                    frame.columns[0])
    lowered = {c.strip().lower(): c for c in frame.columns}
    price_col = next((lowered[name] for name in PRICE_COLUMNS if name in lowered), None)
    if price_col is None:
        raise ValueError(f"no price column found among {list(frame.columns)}")
    index = pd.to_datetime(frame[date_col])
    return pd.Series(frame[price_col].to_numpy(), index=index, name="close")


def _from_yahoo(ticker: str, years: float) -> pd.Series:
    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError("yfinance is not installed: pip install yfinance") from exc

    start = pd.Timestamp.today().normalize() - pd.Timedelta(days=int(years * 365.25))
    frame = yf.download(ticker, start=start, auto_adjust=True, progress=False)
    if frame.empty:
        raise RuntimeError(f"no data received for {ticker}")
    close = frame["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    close.name = "close"
    return close
