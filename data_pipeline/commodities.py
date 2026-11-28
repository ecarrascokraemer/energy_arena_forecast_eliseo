"""TTF gas and EU carbon (EUA) prices, daily, from Yahoo Finance (yfinance).

- ``TTF=F``: ICE Endex Dutch TTF natural gas, continuous front-month future
  [EUR/MWh], history from 2017.
- ``CO2.L``: SparkChange Physical Carbon EUA ETC on the LSE [EUR], tracks the
  EUA spot price (minus a small fee), history from 2021.

Stored as ``data/market/commodities_daily.parquet`` with one row per trading
day: ``date, ttf_close, eua_close`` (+ open/high/low).  As-of rule for
features: for delivery day D with a cut-off on D-1 the last *complete* close
is the one of the trading day before D-1 (D-1's own close comes after the
cut-off).

Yahoo's terms forbid redistributing the data -> ``data/`` is git-ignored.
"""

from __future__ import annotations

import pandas as pd

from data_pipeline.config import MARKET_DIR
from data_pipeline.store import upsert

PATH = MARKET_DIR / "commodities_daily.parquet"
TICKERS = {"ttf": "TTF=F", "eua": "CO2.L"}


def _download(ticker: str, period: str) -> pd.DataFrame:
    import yfinance as yf

    history = yf.Ticker(ticker).history(period=period, interval="1d", auto_adjust=False)
    if history.empty:
        raise RuntimeError(f"no data from Yahoo for {ticker}")
    history.index = pd.to_datetime(history.index).tz_localize(None).normalize()
    return history[["Open", "High", "Low", "Close"]]


def update(*, full: bool = False) -> int:
    period = "max" if full or not PATH.is_file() else "1mo"
    frames = []
    for name, ticker in TICKERS.items():
        data = _download(ticker, period)
        data.columns = [f"{name}_{c.lower()}" for c in data.columns]
        frames.append(data)
    merged = pd.concat(frames, axis=1).sort_index().rename_axis("date").reset_index()
    merged["date"] = merged["date"].dt.date
    upsert(PATH, merged, ["date"])
    print(f"  commodities: {len(merged)} rows ({period})", flush=True)
    return len(merged)
