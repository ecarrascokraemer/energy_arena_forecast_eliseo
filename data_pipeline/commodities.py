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


CHART_URL = "https://query2.finance.yahoo.com/v8/finance/chart/{ticker}"


def _download_direct(ticker: str, period: str) -> pd.DataFrame:
    """Yahoo chart API without yfinance's cookie/crumb step (fallback)."""
    import requests

    response = requests.get(CHART_URL.format(ticker=ticker), params={"range": period, "interval": "1d"},
                            headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
    response.raise_for_status()
    result = response.json()["chart"]["result"][0]
    quote = result["indicators"]["quote"][0]
    index = (pd.to_datetime(result["timestamp"], unit="s", utc=True)
             .tz_convert(result["meta"]["exchangeTimezoneName"]).tz_localize(None).normalize())
    frame = pd.DataFrame({"Open": quote["open"], "High": quote["high"], "Low": quote["low"],
                          "Close": quote["close"]}, index=index, dtype="float64").dropna(how="all")
    return frame[~frame.index.duplicated(keep="last")]


def _download(ticker: str, period: str) -> pd.DataFrame:
    try:
        import yfinance as yf

        history = yf.Ticker(ticker).history(period=period, interval="1d", auto_adjust=False)
    except Exception:  # noqa: BLE001 - yfinance breaks regularly on Yahoo changes
        history = pd.DataFrame()
    if history.empty:
        history = _download_direct(ticker, period)
    if history.empty:
        raise RuntimeError(f"no data from Yahoo for {ticker}")
    history.index = pd.to_datetime(history.index)
    if history.index.tz is not None:
        history.index = history.index.tz_localize(None)
    history.index = history.index.normalize()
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
