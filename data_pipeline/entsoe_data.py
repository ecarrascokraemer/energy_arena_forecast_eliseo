"""ENTSO-E Transparency data for DE-LU.

- ``load_forecast_da.parquet``: day-ahead total load forecast (A65/A01),
  15 min, MW.  Published once on D-1, normally before ~10:00 local
  (ENTSO-E deadline: 2 h before day-ahead gate closure).  For cut-offs before
  ~10:30 it is NOT yet available and must not be used as a feature.
- ``prices_da.parquet``: day-ahead prices (EUR/MWh), the target.  Native
  resolution: 60 min until 2025-09-30, 15 min since the 15-min MTU go-live.

Columns: ``timestamp`` (UTC, interval start), value column, ``resolution_min``.
Requires ``ENTSOE_API_KEY`` in ``.env``.
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from data_pipeline.config import ENTSOE_AREA, MARKET_DIR, TIMEZONE, env_value
from data_pipeline.store import read_parquet, upsert

HISTORY_START = date(2023, 1, 1)
LOAD_PATH = MARKET_DIR / "load_forecast_da.parquet"
PRICE_PATH = MARKET_DIR / "prices_da.parquet"


def _client():
    from entsoe import EntsoePandasClient

    key = env_value("ENTSOE_API_KEY")
    if not key:
        raise RuntimeError("ENTSOE_API_KEY missing in .env")
    return EntsoePandasClient(api_key=key)


def _to_frame(obj, column: str) -> pd.DataFrame:
    if isinstance(obj, pd.DataFrame):
        obj = obj.select_dtypes("number").iloc[:, 0]
    series = obj.dropna().sort_index()
    series = series[~series.index.duplicated(keep="last")]
    frame = series.rename(column).rename_axis("timestamp").reset_index()
    frame["timestamp"] = frame["timestamp"].dt.tz_convert("UTC")
    frame["resolution_min"] = resolution_minutes(frame["timestamp"])
    return frame


def resolution_minutes(timestamps: pd.Series) -> pd.Series:
    """Interval length per row (15 or 60 min); gaps do not distort it."""
    step = timestamps.diff().dt.total_seconds().div(60).shift(-1)
    step = step.where(step.isin([15, 30, 60]))
    return step.ffill().bfill().astype("int16")


def _chunks(start: date, end: date, days: int = 31):
    current = start
    while current < end:
        stop = min(current + timedelta(days=days), end)
        yield current, stop
        current = stop


def _fetch(kind: str, start: date, end: date) -> pd.DataFrame:
    client = _client()
    parts = []
    for lo, hi in _chunks(start, end):
        a = pd.Timestamp(lo, tz=TIMEZONE)
        b = pd.Timestamp(hi, tz=TIMEZONE)
        try:
            if kind == "load":
                parts.append(_to_frame(client.query_load_forecast(ENTSOE_AREA, start=a, end=b), "load_forecast_mw"))
            else:
                parts.append(_to_frame(client.query_day_ahead_prices(ENTSOE_AREA, start=a, end=b), "price_eur_mwh"))
            print(f"  ENTSO-E {kind} {lo} .. {hi}: ok", flush=True)
        except Exception as exc:  # NoMatchingDataError etc.
            print(f"  ENTSO-E {kind} {lo} .. {hi}: {type(exc).__name__}", flush=True)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _resume_start(path, default: date) -> date:
    existing = read_parquet(path)
    if existing is None or existing.empty:
        return default
    last = existing["timestamp"].max().tz_convert(TIMEZONE).date()
    return min(last - timedelta(days=3), date.today())


def update(kind: str, *, start: date | None = None) -> int:
    """``kind`` in {'load', 'prices'}; fetches until D+2 (tomorrow's data)."""
    path = LOAD_PATH if kind == "load" else PRICE_PATH
    begin = start or _resume_start(path, HISTORY_START)
    frame = _fetch(kind, begin, date.today() + timedelta(days=2))
    if frame.empty:
        return 0
    upsert(path, frame, ["timestamp"])
    return len(frame)
