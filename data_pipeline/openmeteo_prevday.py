"""ICON-D2 day-before forecasts from the Open-Meteo Previous Runs API (winter history proxy).

Why: ICON-D2 *single runs* (``openmeteo_runs``, exact and leak-free) exist at
Open-Meteo only from 2026-04.  For earlier periods (e.g. winter 2025/26) the
Previous Runs API offers ``<variable>_previous_day1``: for every valid hour
the value of the ICON-D2 run issued about 24 h before the run that is newest
for that hour, i.e. a forecast with ~24-27 h lead.

Caveat (document in the paper): this is a *stitched* series, not one run.  A
D-1 cut-off really sees ICON-D2 03Z/06Z with 18-44 h lead; ``previous_day1``
has 24-27 h lead for every hour of D -> slightly optimistic for the late
hours of D, slightly pessimistic for the early ones.  Use it for D-1 features
in periods without single runs, and compare it with the single runs on the
overlap (2026-04 ..).  ``previous_day2`` does not exist for ICON-D2 (48 h
horizon) -> D-2/D-3 use ECMWF single runs.

Fields as in ``openmeteo_runs`` (u10, v10, ASWDIR_S, ASWDIFD_S) plus hub-height
wind u120/v120 [m/s]; wind components are derived from speed + direction
(the API has no previous-day components at 120 m).  One representative point
per C=25 cluster, C=5/C=1 area-weighted.

Output ``data/weather/icon_d2_prevday1/c*/<field>.parquet``:
``timestamp (UTC, interval start), cluster_0..``.
"""

from __future__ import annotations

import time
from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests

from data_pipeline.clusters import aggregate_from_source, cluster_columns, representative_points
from data_pipeline.config import CLUSTERS, WEATHER_DIR
from data_pipeline.store import read_parquet, upsert

URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
FOLDER = WEATHER_DIR / "icon_d2_prevday1"
HISTORY_START = date(2024, 10, 1)
SPEED_DIR = {"10m": ("u10", "v10"), "120m": ("u120", "v120")}
RADIATION = {"direct_radiation": "ASWDIR_S", "diffuse_radiation": "ASWDIFD_S"}
CHUNK_DAYS = 14          # Open-Meteo counts one call per location and 2 weeks


def directory(n_clusters: int):
    return FOLDER / f"c{n_clusters}"


def _fetch(start: date, end: date) -> dict[str, np.ndarray] | None:
    points = representative_points(25)
    hourly = [f"{kind}_{level}_previous_day1" for level in SPEED_DIR for kind in ("wind_speed", "wind_direction")]
    hourly += [f"{name}_previous_day1" for name in RADIATION]
    params = {
        "latitude": ",".join(f"{v:.2f}" for v in points["lat"]),
        "longitude": ",".join(f"{v:.2f}" for v in points["lon"]),
        "hourly": ",".join(hourly), "models": "icon_d2", "wind_speed_unit": "ms", "timezone": "GMT",
        "start_date": start.isoformat(), "end_date": end.isoformat(),
    }
    response = requests.get(URL, params=params, timeout=180)
    if response.status_code == 429:
        raise RuntimeError("Open-Meteo rate limit reached; rerun later")
    payload = response.json()
    if isinstance(payload, dict) and payload.get("error"):
        raise RuntimeError(f"Open-Meteo previous runs: {payload.get('reason')}")
    payload = payload if isinstance(payload, list) else [payload]
    stamps = pd.DatetimeIndex(pd.to_datetime(payload[0]["hourly"]["time"], utc=True))
    grid = {name: np.column_stack([np.array(loc["hourly"][name], dtype=float) for loc in payload])
            for name in hourly}
    out = {"timestamp": stamps}
    for level, (u_name, v_name) in SPEED_DIR.items():
        speed = grid[f"wind_speed_{level}_previous_day1"]
        direction = np.deg2rad(grid[f"wind_direction_{level}_previous_day1"])
        out[u_name], out[v_name] = -speed * np.sin(direction), -speed * np.cos(direction)
    for name, field in RADIATION.items():
        out[field] = grid[f"{name}_previous_day1"]
    return out


def _store(data: dict) -> int:
    stamps = data.pop("timestamp")
    rows = 0
    for field, fine in data.items():
        field_stamps = stamps
        if field in RADIATION.values():     # preceding-hour mean -> interval start
            fine, field_stamps = fine[1:], stamps[1:] - pd.Timedelta(hours=1)
        keep = ~np.isnan(fine).all(axis=1)
        for n in CLUSTERS:
            matrix = fine if n == 25 else aggregate_from_source(fine, 25, n)
            frame = pd.DataFrame(matrix[keep].astype("float32"), columns=cluster_columns(n))
            frame.insert(0, "timestamp", field_stamps[keep])
            upsert(directory(n) / f"{field}.parquet", frame, ["timestamp"])
        rows = max(rows, int(keep.sum()))
    return rows


def update(*, start: date | None = None, end: date | None = None) -> int:
    """Fetch ``start`` (default: resume 3 days before the newest stored hour) .. ``end`` (today)."""
    existing = read_parquet(directory(25) / "u10.parquet")
    if start is None:
        start = (HISTORY_START if existing is None or existing.empty
                 else existing["timestamp"].max().date() - timedelta(days=3))
    end = end or date.today()
    total, day = 0, start
    while day <= end:
        chunk_end = min(day + timedelta(days=CHUNK_DAYS - 1), end)
        total += _store(_fetch(day, chunk_end))
        print(f"  ICON-D2 previous_day1 {day} .. {chunk_end}", flush=True)
        day = chunk_end + timedelta(days=1)
        time.sleep(20)       # 25 locations x 1 call -> stay far below 600 calls/min
    return total
