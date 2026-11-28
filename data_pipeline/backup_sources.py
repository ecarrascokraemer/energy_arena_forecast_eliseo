"""Second official sources, used to cross-check ENTSO-E and fill its gaps.

``energy_charts``  Fraunhofer ISE Energy-Charts API: DE-LU day-ahead price,
                   15 min (CC BY 4.0, data from Bundesnetzagentur | SMARD.de).
                   -> ``data/market/backup/prices_da_energy_charts.parquet``
``smard``          Bundesnetzagentur SMARD chart API: official day-ahead
                   forecasts (load, wind onshore, wind offshore, PV) and actual
                   generation, 15 min, Germany (without Luxembourg, so ~0.5-1 %
                   below ENTSO-E DE-LU).  SMARD publishes MWh per quarter hour;
                   values are converted to MW (x4).
                   -> ``data/market/backup/smard.parquet`` (one column per series)

``load_prices()`` returns the day-ahead price series used as model target:
ENTSO-E first, gaps filled from Energy-Charts (column ``source``).
"""

from __future__ import annotations

import time
from datetime import date, timedelta

import pandas as pd
import requests

from data_pipeline.config import MARKET_DIR, TIMEZONE
from data_pipeline.entsoe_data import PRICE_PATH, resolution_minutes
from data_pipeline.store import read_parquet, upsert

BACKUP_DIR = MARKET_DIR / "backup"
EC_PATH = BACKUP_DIR / "prices_da_energy_charts.parquet"
SMARD_PATH = BACKUP_DIR / "smard.parquet"
HISTORY_START = date(2023, 1, 1)
HEADERS = {"User-Agent": "energy-arena-seminar-data-pipeline"}

# SMARD filter id -> (region, column)
SMARD_SERIES = {
    411: ("DE", "smard_load_forecast_mw"),
    123: ("DE", "smard_wind_onshore_forecast_mw"),
    3791: ("DE", "smard_wind_offshore_forecast_mw"),
    125: ("DE", "smard_solar_forecast_mw"),
    4067: ("DE", "smard_wind_onshore_actual_mw"),
    1225: ("DE", "smard_wind_offshore_actual_mw"),
    4068: ("DE", "smard_solar_actual_mw"),
    410: ("DE", "smard_load_actual_mw"),
    4169: ("DE-LU", "smard_price_eur_mwh"),
}


def _get_json(url: str, params=None, attempts: int = 6):
    for attempt in range(attempts):
        response = requests.get(url, params=params, headers=HEADERS, timeout=60)
        if response.status_code == 429:
            time.sleep(min(120, 10 * 2 ** attempt))
            continue
        response.raise_for_status()
        return response.json()
    raise RuntimeError(f"rate limited: {url}")


def _resume(path, default: date) -> date:
    existing = read_parquet(path)
    if existing is None or existing.empty:
        return default
    return existing["timestamp"].max().tz_convert(TIMEZONE).date() - timedelta(days=3)


# --------------------------------------------------------------------------
# Energy-Charts price
# --------------------------------------------------------------------------
def update_energy_charts(*, start: date | None = None) -> int:
    begin = start or _resume(EC_PATH, HISTORY_START)
    end = date.today() + timedelta(days=2)
    parts, current = [], begin
    while current < end:
        stop = min(current + timedelta(days=31), end)
        data = _get_json("https://api.energy-charts.info/price",
                         {"bzn": "DE-LU", "start": current.isoformat(), "end": stop.isoformat()})
        if data.get("unix_seconds"):
            frame = pd.DataFrame({
                "timestamp": pd.to_datetime(data["unix_seconds"], unit="s", utc=True),
                "price_eur_mwh": pd.to_numeric(data["price"], errors="coerce"),
            }).dropna()
            parts.append(frame)
        print(f"  Energy-Charts price {current} .. {stop}: {len(parts[-1]) if parts else 0} rows", flush=True)
        current = stop
        time.sleep(3)
    if not parts:
        return 0
    frame = pd.concat(parts, ignore_index=True).drop_duplicates("timestamp").sort_values("timestamp")
    frame["resolution_min"] = resolution_minutes(frame["timestamp"])
    upsert(EC_PATH, frame, ["timestamp"])
    return len(frame)


# --------------------------------------------------------------------------
# SMARD
# --------------------------------------------------------------------------
def _smard_series(filter_id: int, region: str, start: date) -> pd.Series:
    base = f"https://www.smard.de/app/chart_data/{filter_id}/{region}"
    index = _get_json(f"{base}/index_quarterhour.json")["timestamps"]
    start_ms = (pd.Timestamp(start, tz=TIMEZONE) - pd.Timedelta(days=7)).value // 10**6
    values = []
    for stamp in (t for t in index if t >= start_ms):
        chunk = _get_json(f"{base}/{filter_id}_{region}_quarterhour_{stamp}.json")["series"]
        values.extend(chunk)
        time.sleep(0.2)
    series = pd.Series(
        [v for _, v in values],
        index=pd.to_datetime([t for t, _ in values], unit="ms", utc=True),
        dtype="float64",
    ).dropna()
    series = series[~series.index.duplicated(keep="last")]
    if filter_id != 4169:      # energy per quarter hour [MWh] -> mean power [MW]
        series = series * 4.0
    return series


def update_smard(*, start: date | None = None) -> int:
    begin = start or _resume(SMARD_PATH, HISTORY_START)
    columns = {}
    for filter_id, (region, column) in SMARD_SERIES.items():
        columns[column] = _smard_series(filter_id, region, begin)
        print(f"  SMARD {column}: {len(columns[column])} values from {begin}", flush=True)
    frame = pd.DataFrame(columns).sort_index()
    frame = frame[frame.index >= pd.Timestamp(begin, tz=TIMEZONE)]
    frame = frame.rename_axis("timestamp").reset_index()
    if frame.empty:
        return 0
    existing = read_parquet(SMARD_PATH)
    if existing is not None and not existing.empty:
        # keep older values where the new download has no value for a column
        old = existing.set_index("timestamp").reindex(frame["timestamp"])
        frame = frame.set_index("timestamp").combine_first(old).reset_index()
    upsert(SMARD_PATH, frame, ["timestamp"])
    return len(frame)


# --------------------------------------------------------------------------
# Merged target
# --------------------------------------------------------------------------
def load_prices() -> pd.DataFrame:
    """Day-ahead prices: ENTSO-E, gaps filled from Energy-Charts."""
    entsoe = read_parquet(PRICE_PATH)
    backup = read_parquet(EC_PATH)
    if entsoe is None:
        raise FileNotFoundError(PRICE_PATH)
    entsoe = entsoe.assign(source="entsoe")
    if backup is None or backup.empty:
        return entsoe
    # fill only delivery days that ENTSO-E lacks completely (no mixing of
    # hourly ENTSO-E values with 15-min backup values within one day)
    def local_day(frame):
        return frame["timestamp"].dt.tz_convert(TIMEZONE).dt.date

    missing = backup[~local_day(backup).isin(set(local_day(entsoe)))]
    combined = pd.concat([entsoe, missing.assign(source="energy_charts")], ignore_index=True)
    return combined.sort_values("timestamp").reset_index(drop=True)
