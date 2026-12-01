"""ENTSO-E Transparency data for DE-LU (requires ``ENTSOE_API_KEY`` in ``.env``).

Datasets (``data/market/<name>.parquet``, ``timestamp`` = UTC interval start):

``load``          ``load_forecast_da``   day-ahead total load forecast (A65/A01), 15 min.
                  Published on D-1, normally before ~10:00 local.
``load_actual``   ``load_actual``        actual total load (A65/A16), 15 min (training
                  target for an own load model).
``prices``        ``prices_da``          day-ahead prices (A44), the target.  60 min until
                  2025-09-30, 15 min since the 15-min MTU go-live.
``res_forecast``  ``res_forecast_da``    official TSO day-ahead forecasts (A69) for solar,
                  wind offshore, wind onshore [MW], 15 min.  Published only in the
                  afternoon/evening of D-1 (legal deadline 18:00), i.e. AFTER the 12:00
                  cut-off: use as benchmark / training target, not as a live feature.
``generation``    ``generation_actual``  actual generation per production type (A75)
                  [MW], 15 min (target for the weather -> wind/PV model).

Vintages: forecasts for future delivery days are also logged with their
download time in ``data/market/vintages/<name>.parquet`` (``fetched_at``).
This records *when* each forecast was first available, which ENTSO-E does not
expose, and allows exact as-of features later.
"""

from __future__ import annotations

import re
from datetime import date, timedelta

import pandas as pd

from data_pipeline.config import ENTSOE_AREA, MARKET_DIR, TIMEZONE, env_value
from data_pipeline.store import read_parquet, upsert

HISTORY_START = date(2023, 1, 1)
VINTAGE_DIR = MARKET_DIR / "vintages"

DATASETS = {
    # kind: (file stem, client method, value column for single series, log vintages)
    "load": ("load_forecast_da", "query_load_forecast", "load_forecast_mw", True),
    "load_actual": ("load_actual", "query_load", "load_actual_mw", False),
    "prices": ("prices_da", "query_day_ahead_prices", "price_eur_mwh", False),
    "res_forecast": ("res_forecast_da", "query_wind_and_solar_forecast", None, True),
    "generation": ("generation_actual", "query_generation", None, False),
}
LOAD_PATH = MARKET_DIR / "load_forecast_da.parquet"
PRICE_PATH = MARKET_DIR / "prices_da.parquet"


def path_for(kind: str):
    return MARKET_DIR / f"{DATASETS[kind][0]}.parquet"


def _client():
    from entsoe import EntsoePandasClient

    key = env_value("ENTSOE_API_KEY")
    if not key:
        raise RuntimeError("ENTSOE_API_KEY missing in .env")
    return EntsoePandasClient(api_key=key, timeout=90, retry_count=3, retry_delay=10)


def _snake(name) -> str:
    if isinstance(name, tuple):
        kind = name[1] if len(name) > 1 else ""
        name = name[0] + ("_consumption" if "Consumption" in kind else "")
    return re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_") + "_mw"


def resolution_minutes(timestamps: pd.Series) -> pd.Series:
    """Interval length per row (15 or 60 min); gaps do not distort it."""
    step = timestamps.diff().dt.total_seconds().div(60).shift(-1)
    step = step.where(step.isin([15, 30, 60]))
    return step.ffill().bfill().astype("int16")


def _to_frame(obj, column: str | None) -> pd.DataFrame:
    if isinstance(obj, pd.Series):
        frame = obj.rename(column).to_frame()
    elif column is not None:
        frame = obj.select_dtypes("number").iloc[:, [0]].set_axis([column], axis=1)
    else:
        frame = obj.copy()
        frame.columns = [_snake(c) for c in frame.columns]
    frame = frame.sort_index()
    frame = frame[~frame.index.duplicated(keep="last")].dropna(how="all")
    frame = frame.rename_axis("timestamp").reset_index()
    frame["timestamp"] = frame["timestamp"].dt.tz_convert("UTC")
    frame["resolution_min"] = resolution_minutes(frame["timestamp"])
    return frame


def _chunks(start: date, end: date, days: int = 31):
    current = start
    while current < end:
        stop = min(current + timedelta(days=days), end)
        yield current, stop
        current = stop


def _fetch(kind: str, start: date, end: date) -> pd.DataFrame:
    _, method, column, _ = DATASETS[kind]
    client = _client()
    parts = []
    for lo, hi in _chunks(start, end):
        a, b = pd.Timestamp(lo, tz=TIMEZONE), pd.Timestamp(hi, tz=TIMEZONE)
        try:
            parts.append(_to_frame(getattr(client, method)(ENTSOE_AREA, start=a, end=b), column))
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


def _log_vintage(kind: str, frame: pd.DataFrame) -> None:
    """Keep the first-seen version of every future forecast value."""
    now = pd.Timestamp.now(tz="UTC").floor("min")
    future = frame[frame["timestamp"] >= now.normalize()]
    if future.empty:
        return
    future = future.copy()
    future.insert(0, "fetched_at", now)
    path = VINTAGE_DIR / f"{DATASETS[kind][0]}.parquet"
    existing = read_parquet(path)
    if existing is not None and not existing.empty:
        value_columns = [c for c in future.columns if c.endswith("_mw")]
        latest = existing.sort_values("fetched_at").drop_duplicates("timestamp", keep="last")
        merged = future.merge(latest[["timestamp", *value_columns]], on="timestamp",
                              how="left", suffixes=("", "_old"))
        changed = pd.Series(False, index=merged.index)
        for column in value_columns:
            changed |= ~(merged[column] == merged[f"{column}_old"])
        future = future.loc[changed.to_numpy()]
        if future.empty:
            return
    upsert(path, future, ["fetched_at", "timestamp"])


def update(kind: str, *, start: date | None = None) -> int:
    """Fetch ``kind`` from ``start`` (default: resume) until D+2."""
    path = path_for(kind)
    begin = start or _resume_start(path, HISTORY_START)
    frame = _fetch(kind, begin, date.today() + timedelta(days=2))
    if frame.empty:
        return 0
    upsert(path, frame, ["timestamp"])
    if DATASETS[kind][3]:
        _log_vintage(kind, frame)
    return len(frame)
