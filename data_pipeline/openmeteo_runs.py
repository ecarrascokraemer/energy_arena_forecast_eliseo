"""Weather model runs as issued (no look-ahead) from the Open-Meteo Single Runs API,
aggregated to Eiser's clusters.

The Single Runs API returns one specific model run (``run=YYYY-MM-DDTHH:00``)
exactly as it was issued.  This is leak-free, unlike the Historical Forecast /
Previous Runs APIs, which stitch together the newest runs.

Models
------
``ecmwf``    ECMWF IFS, 00 UTC runs, stored from 2025-10-01 (15-min MTU era), 102 h
             (one run serves the D-1, D-2 and D-3 cut-offs).
``icon_om``  DWD ICON-D2, 00/03/06/09 UTC runs (every 3 h before the 12:00
             cut-off), archive from 2026-04, 48 h horizon.  This is the
             *history* for the intraday ICON updates: the DWD-grid store in
             ``icon_d2.py`` only has the 06 UTC run before 2026-11-28.

Variables (as Eiser et al.): ``u10``, ``v10`` [m/s], ``ASWDIR_S`` (direct),
``ASWDIFD_S`` (diffuse) shortwave radiation [W/m2]; plus hub-height wind
components ``u120``/``v120`` (ICON-D2, 120 m) and ``u100``/``v100`` (ECMWF,
100 m).  Runs stored before 2026-12-02 get the hub fields from the
``*_hub`` backlog entries (ICON: 03Z/06Z runs only).  Open-Meteo radiation is
the mean over the *preceding* hour; it is relabelled to the interval start.

Spatial sampling: one representative point per Eiser C=25 cluster (the API
rate limit makes full grids infeasible); C=5 and C=1 are area-weighted
averages of these 25 points.

Output ``data/weather/<model>/c*/<field>.parquet``:
``issue_time (UTC run time), timestamp (UTC), cluster_0..``.

Rate limits (free tier): 600 calls/min, 5,000/h, 10,000/day; every location
counts as one call, so one run = 25 calls.  Backfills are resumable and capped
per invocation (``max_runs``) so live updates never hit the daily limit.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import requests

from data_pipeline.clusters import aggregate_from_source, cluster_columns, representative_points
from data_pipeline.config import CLUSTERS, WEATHER_DIR
from data_pipeline.store import existing_keys, upsert

URL = "https://single-runs-api.open-meteo.com/v1/forecast"
HOURLY = {
    "wind_u_component_10m": "u10",
    "wind_v_component_10m": "v10",
    "direct_radiation": "ASWDIR_S",
    "diffuse_radiation": "ASWDIFD_S",
}
# hub-height wind (modern onshore turbines: ~100-160 m); levels the models offer
HUB_ICON = {"wind_u_component_120m": "u120", "wind_v_component_120m": "v120"}
HUB_ECMWF = {"wind_u_component_100m": "u100", "wind_v_component_100m": "v100"}
SOLAR = {"ASWDIR_S", "ASWDIFD_S"}
SECONDS_BETWEEN_REQUESTS = 18.5   # 25 calls/request -> < 5,000 calls/hour
KEYS = ["issue_time", "timestamp"]


@dataclass(frozen=True)
class ModelSpec:
    api_model: str
    folder: str
    forecast_hours: int
    history_start: date
    run_hours: tuple[int, ...]
    publish_lag_hours: float      # run time -> available at Open-Meteo (approx.)
    hourly: tuple = tuple(HOURLY.items())     # (api name, field) pairs to fetch
    key_field: str = "u10"        # a run counts as stored when this field has it

    def directory(self, n_clusters: int) -> Path:
        return WEATHER_DIR / self.folder / f"c{n_clusters}"


MODELS = {
    "ecmwf": ModelSpec("ecmwf_ifs", "ecmwf_ifs", 102, date(2025, 10, 1), (0,), 6.5,
                       hourly=tuple({**HOURLY, **HUB_ECMWF}.items())),
    "icon_om": ModelSpec("icon_d2", "icon_d2_openmeteo", 48, date(2026, 4, 1), (0, 3, 6, 9), 2.5,
                         hourly=tuple({**HOURLY, **HUB_ICON}.items())),
    # hub-height wind for runs stored before these fields existed (same folders);
    # ICON only for the 03Z/06Z runs that the D-1 cut-offs actually use
    "ecmwf_hub": ModelSpec("ecmwf_ifs", "ecmwf_ifs", 102, date(2025, 10, 1), (0,), 6.5,
                           hourly=tuple(HUB_ECMWF.items()), key_field="u100"),
    "icon_om_hub": ModelSpec("icon_d2", "icon_d2_openmeteo", 48, date(2026, 4, 1), (3, 6), 2.5,
                             hourly=tuple(HUB_ICON.items()), key_field="u120"),
}


class RateLimited(RuntimeError):
    pass


def fetch_run(spec: ModelSpec, run: pd.Timestamp,
              session: requests.Session | None = None) -> dict[int, dict[str, pd.DataFrame]] | None:
    """Fetch one run; ``None`` if Open-Meteo does not have it (yet)."""
    points = representative_points(25)
    params = {
        "latitude": ",".join(f"{v:.2f}" for v in points["lat"]),
        "longitude": ",".join(f"{v:.2f}" for v in points["lon"]),
        "hourly": ",".join(api for api, _ in spec.hourly),
        "models": spec.api_model,
        "run": f"{run:%Y-%m-%dT%H:%M}",
        "forecast_hours": spec.forecast_hours,
        "wind_speed_unit": "ms",
        "timezone": "GMT",
    }
    for attempt in range(3):          # dropped connections happen during long backfills
        try:
            response = (session or requests).get(URL, params=params, timeout=120)
            break
        except requests.ConnectionError:
            if attempt == 2:
                raise
            time.sleep(30 * (attempt + 1))
    if response.status_code == 429:
        raise RateLimited(response.text[:200])
    payload = response.json()
    if isinstance(payload, dict) and payload.get("error"):
        if "not available" in str(payload.get("reason", "")):
            return None
        raise RuntimeError(f"Open-Meteo error {spec.api_model} {run}: {payload.get('reason')}")
    if isinstance(payload, dict):
        payload = [payload]
    stamps = pd.DatetimeIndex(pd.to_datetime(payload[0]["hourly"]["time"], utc=True))
    result: dict[int, dict[str, pd.DataFrame]] = {n: {} for n in CLUSTERS}
    for api_name, field in spec.hourly:
        fine = np.column_stack([
            np.array(location["hourly"][api_name], dtype=float) for location in payload
        ])  # (time x 25)
        if np.isnan(fine).all():
            return None          # run listed but not filled yet
        # A fresh run with gaps may still be uploading: do not store it, the
        # next call retries.  Old runs keep their (rare) archive gaps.
        recent = run > pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=3)
        check = fine[1:] if field in SOLAR else fine
        if recent and np.isnan(check).any():
            return None
        field_stamps = stamps
        if field in SOLAR:      # preceding-hour mean -> interval start; first value undefined
            fine, field_stamps = fine[1:], stamps[1:] - pd.Timedelta(hours=1)
        for n in CLUSTERS:
            matrix = fine if n == 25 else aggregate_from_source(fine, 25, n)
            frame = pd.DataFrame(matrix.astype("float32"), columns=cluster_columns(n))
            frame.insert(0, "timestamp", field_stamps)
            frame.insert(0, "issue_time", run)
            result[n][field] = frame
    return result


def _flush(spec: ModelSpec, buffer: list) -> None:
    if not buffer:
        return
    for n in CLUSTERS:
        for field in buffer[0][n]:
            frame = pd.concat([r[n][field] for r in buffer], ignore_index=True)
            upsert(spec.directory(n) / f"{field}.parquet", frame, KEYS)
    buffer.clear()


def _unavailable_file(spec: ModelSpec) -> Path:
    return WEATHER_DIR / spec.folder / "unavailable_runs.txt"


def known_unavailable(spec: ModelSpec) -> set[pd.Timestamp]:
    path = _unavailable_file(spec)
    if not path.is_file():
        return set()
    return {pd.Timestamp(line.strip()) for line in path.read_text().splitlines() if line.strip()}


def _remember_unavailable(spec: ModelSpec, runs: list[pd.Timestamp]) -> None:
    """Runs older than 3 days that Open-Meteo lacks are not retried."""
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=3)
    old = sorted(known_unavailable(spec) | {r for r in runs if r < cutoff})
    if old:
        path = _unavailable_file(spec)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(t.isoformat() for t in old) + "\n")


def stored_runs(spec: ModelSpec) -> set[pd.Timestamp]:
    return {pd.Timestamp(t) for t in existing_keys(spec.directory(25) / f"{spec.key_field}.parquet", "issue_time")}


def missing_runs(spec: ModelSpec, start: date, run_hours=None) -> list[pd.Timestamp]:
    """Runs between ``start`` and now that should exist but are not stored, newest first."""
    now = pd.Timestamp.now(tz="UTC")
    hours = run_hours or spec.run_hours
    runs = [
        pd.Timestamp(datetime(d.year, d.month, d.day, h, tzinfo=timezone.utc))
        for d in pd.date_range(start, now.date(), freq="D").date
        for h in hours
    ]
    runs = [r for r in runs if r + pd.Timedelta(hours=spec.publish_lag_hours) <= now]
    have = stored_runs(spec) | known_unavailable(spec)
    return sorted((r for r in runs if r not in have), reverse=True)


def update(model: str, *, start: date | None = None, run_hours=None, max_runs: int | None = None,
           log: Callable[[str], None] = print) -> list[str]:
    """Fetch missing runs (newest first).  Without ``start`` only the last 3 days."""
    return update_many([model], start=start, run_hours=run_hours, max_runs=max_runs, log=log)


def update_many(models, *, start: date | None = None, run_hours=None, max_runs: int | None = None,
                log: Callable[[str], None] = print) -> list[str]:
    """Fetch missing runs of several models in one queue, newest run first.

    ``start=None`` -> only the last 3 days; otherwise from ``max(start, history_start)``
    of each model.  Recent gaps of all models are thus closed before older history.
    """
    default = datetime.now(timezone.utc).date() - timedelta(days=3)
    todo = []
    for model in models:
        spec = MODELS[model]
        begin = max(start or default, spec.history_start)
        todo += [(run, model) for run in missing_runs(spec, begin, run_hours)]
    todo.sort(key=lambda item: (item[0], item[1]), reverse=True)
    if max_runs is not None:
        todo = todo[:max_runs]
    log(f"{'+'.join(MODELS[m].api_model for m in models)}: {len(todo)} run(s) to fetch")
    done, unavailable = [], []
    buffers = {m: [] for m in models}
    skipped = {m: [] for m in models}
    session = requests.Session()
    try:
        for i, (run, model) in enumerate(todo):
            spec = MODELS[model]
            began = time.monotonic()
            try:
                result = fetch_run(spec, run, session)
            except RateLimited as exc:
                log(f"  rate limit reached ({exc}); rerun later to continue")
                break
            label = f"{model} {run:%Y-%m-%d %H}Z"
            if result is None:
                unavailable.append(label)
                skipped[model].append(run)
            else:
                buffers[model].append(result)
                done.append(label)
            if sum(len(b) for b in buffers.values()) >= 20:
                for m, buffer in buffers.items():
                    _flush(MODELS[m], buffer)
                log(f"  {len(done)} runs stored (last {done[-1]})")
            if i < len(todo) - 1:
                time.sleep(max(0.0, SECONDS_BETWEEN_REQUESTS - (time.monotonic() - began)))
    finally:
        for m in models:
            _flush(MODELS[m], buffers[m])
            _remember_unavailable(MODELS[m], skipped[m])
    if unavailable:
        log(f"  not available at Open-Meteo: {', '.join(unavailable[:8])}"
            f"{' ...' if len(unavailable) > 8 else ''} ({len(unavailable)} runs)")
    return done


def backlog(model: str) -> int:
    spec = MODELS[model]
    return len(missing_runs(spec, spec.history_start))
