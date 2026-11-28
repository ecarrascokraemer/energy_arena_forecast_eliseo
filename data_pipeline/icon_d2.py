"""DWD ICON-D2 cluster histories, reproducing Eiser et al. (2026).

Method (identical to ``eiser-pipeline``):

- Run: ICON-D2 issued on D-1 at 06 UTC (available on DWD opendata ~08:30
  local), leads 0..48 h, regular-lat-lon grid (0.02 deg).  Beyond Eiser,
  the 00/03/09 UTC runs are stored the same way (``run_hour`` column), so
  the forecast can be refreshed every 3 h up to the 12:00 cut-off.
  Approximate availability (local): 00Z ~02:30, 03Z ~05:30, 06Z ~08:30,
  09Z ~11:30.
- Variables: ``u_10m``, ``v_10m`` (hourly, m/s) and ``aswdir_s``,
  ``aswdifd_s`` (direct / diffuse shortwave, 15 min, W/m2).
- Spatial aggregation: plain mean over all grid points of each fixed
  KMeans cluster (C=1, 5, 25).
- Solar fields are published as averages since run start; they are converted
  to interval-mean flux (``compute_step_flux``) and labelled with the
  interval start (timestamp - 15 min).
- Only the 24 h of the local delivery day D are stored.

Output format equals Eiser's consolidated history (``data/icon/c*/<field>.parquet``):
columns ``delivery_date, issue_date, run_hour, timestamp (UTC), cluster_0..``.

IMPORTANT: DWD opendata only keeps the most recent run of each hour, so
``update`` must run every day (after ~08:30 local) - a missed day cannot be
downloaded later.
"""

from __future__ import annotations

import bz2
import re
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from data_pipeline.clusters import cluster_columns, load_clustering
from data_pipeline.config import CLUSTERS, TIMEZONE, icon_dir
from data_pipeline.store import upsert, write_parquet

DWD_URL = "https://opendata.dwd.de/weather/nwp/icon-d2/grib"
LEADS = tuple(range(49))
# DWD variable folder -> stored field name (Eiser naming)
VARIABLES = {
    "u_10m": "u10",
    "v_10m": "v10",
    "aswdir_s": "ASWDIR_S",
    "aswdifd_s": "ASWDIFD_S",
}
SOLAR_FIELDS = {"ASWDIR_S", "ASWDIFD_S"}
FREQUENCY = {"u10": "1h", "v10": "1h", "ASWDIR_S": "15min", "ASWDIFD_S": "15min"}
KEYS = ["delivery_date", "run_hour", "timestamp"]


# --------------------------------------------------------------------------
# Download
# --------------------------------------------------------------------------
def _file_url(issue: date, run_hour: str, variable: str, lead: int) -> str:
    name = (
        "icon-d2_germany_regular-lat-lon_single-level_"
        f"{issue:%Y%m%d}{run_hour}_{lead:03d}_2d_{variable}.grib2.bz2"
    )
    return f"{DWD_URL}/{run_hour}/{variable}/{name}"


def available_issue_dates(run_hour: str = "06") -> list[date]:
    """Issue dates of ``run_hour`` currently published on DWD opendata."""
    listing = requests.get(f"{DWD_URL}/{run_hour}/u_10m/", timeout=60).text
    tokens = set(re.findall(rf"single-level_(\d{{8}}){run_hour}_048_2d_u_10m", listing))
    return sorted(date(int(t[:4]), int(t[4:6]), int(t[6:])) for t in tokens)


def _download(url: str, destination: Path, attempts: int = 4) -> Path:
    last: Exception | None = None
    for _ in range(attempts):
        try:
            with requests.get(url, stream=True, timeout=(15, 120)) as response:
                response.raise_for_status()
                with open(destination, "wb") as handle:
                    shutil.copyfileobj(response.raw, handle)
            with bz2.open(destination, "rb") as check:
                if check.read(4) != b"GRIB":
                    raise ValueError(f"not a GRIB file: {url}")
            return destination
        except (requests.RequestException, OSError, ValueError, EOFError) as exc:
            last = exc
    raise RuntimeError(f"download failed: {url}: {last}")


# --------------------------------------------------------------------------
# Decoding and aggregation
# --------------------------------------------------------------------------
def _read_grib(path_bz2: Path):
    import xarray as xr

    grib = path_bz2.with_suffix("")  # strip .bz2
    with bz2.open(path_bz2, "rb") as src, open(grib, "wb") as dst:
        shutil.copyfileobj(src, dst)
    with xr.open_dataset(grib, engine="cfgrib", backend_kwargs={"indexpath": ""}) as ds:
        name = list(ds.data_vars)[0]
        values = np.asarray(ds[name].values, dtype=float)
        valid = ds.get("valid_time")
        times = np.atleast_1d((valid if valid is not None else ds["time"]).values)
        step_type = str(ds[name].attrs.get("GRIB_stepType", "")).lower()
        lat = np.asarray(ds.latitude.values)
        lon = np.asarray(ds.longitude.values)
    grib.unlink(missing_ok=True)
    if values.ndim == 2:
        values = values[np.newaxis, ...]
    n = min(len(times), values.shape[0])
    return values[:n], pd.to_datetime(times[:n]), step_type, lat, lon


class _ClusterAggregator:
    """Maps the regular ICON-D2 grid to the fixed cluster assignments once."""

    def __init__(self, lat: np.ndarray, lon: np.ndarray, clusters=CLUSTERS):
        self.shape = (len(lat), len(lon))
        lat_index = pd.Index(np.rint(lat / 0.02).astype(int))
        lon_index = pd.Index(np.rint(lon / 0.02).astype(int))
        self.maps = {}
        for n in clusters:
            clustering = load_clustering(n)
            rows = lat_index.get_indexer(clustering["ilat"])
            cols = lon_index.get_indexer(clustering["ilon"])
            if (rows < 0).any() or (cols < 0).any():
                raise ValueError(f"ICON grid does not contain all C={n} cluster points")
            flat = rows * self.shape[1] + cols
            self.maps[n] = (flat, clustering["cluster_id"].to_numpy(dtype=int))

    def means(self, field_2d: np.ndarray, n: int) -> np.ndarray:
        flat, labels = self.maps[n]
        values = field_2d.reshape(-1)[flat]
        valid = ~np.isnan(values)
        sums = np.bincount(labels[valid], weights=values[valid], minlength=n)
        counts = np.bincount(labels[valid], minlength=n)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(counts > 0, sums / counts, np.nan)


def compute_step_flux(timestamps, flux_values) -> np.ndarray:
    """Eiser et al.: convert 'average since run start' to interval-mean flux."""
    t = pd.to_datetime(timestamps)
    mean_since_start = np.asarray(flux_values, dtype=float)
    if len(mean_since_start) < 2:
        return mean_since_start
    seconds = np.asarray((t - t[0]) / np.timedelta64(1, "s"), dtype=float)
    energy = mean_since_start * seconds
    flux = np.full_like(mean_since_start, np.nan, dtype=float)
    dt = np.diff(seconds)
    ok = dt != 0
    flux[1:][ok] = np.diff(energy)[ok] / dt[ok]
    return np.clip(flux, 0, None)


def _delivery_slice(field: str, ts: pd.DatetimeIndex, values: np.ndarray,
                    *, issue: date, run_hour: str, delivery: date, n: int) -> pd.DataFrame:
    frame = pd.DataFrame(values, columns=cluster_columns(n))
    stamps = pd.Series(ts.tz_localize("UTC") if ts.tz is None else ts.tz_convert("UTC"))
    if field in SOLAR_FIELDS:
        stamps = stamps - pd.Timedelta(minutes=15)
    local = stamps.dt.tz_convert(TIMEZONE)
    start = pd.Timestamp(delivery, tz=TIMEZONE)
    selected = ((local >= start) & (local < start + pd.DateOffset(days=1))).to_numpy()
    frame = frame.loc[selected].reset_index(drop=True)
    frame.insert(0, "timestamp", stamps[selected].reset_index(drop=True))
    frame = frame.groupby("timestamp", as_index=False).mean()
    expected = pd.date_range(start, start + pd.DateOffset(days=1), freq=FREQUENCY[field],
                             inclusive="left").tz_convert("UTC")
    if not pd.DatetimeIndex(frame["timestamp"]).equals(expected) or frame.isna().any().any():
        raise RuntimeError(f"incomplete {field} for delivery {delivery} run {run_hour}")
    frame.insert(0, "run_hour", run_hour)
    frame.insert(0, "issue_date", issue.isoformat())
    frame.insert(0, "delivery_date", delivery.isoformat())
    return frame


def process_run(issue: date, run_hour: str = "06", *, workers: int = 8) -> dict[int, dict[str, pd.DataFrame]]:
    """Download one ICON-D2 run and return ``{C: {field: delivery-day frame}}``."""
    delivery = issue + timedelta(days=1)
    result: dict[int, dict[str, pd.DataFrame]] = {n: {} for n in CLUSTERS}
    aggregator: _ClusterAggregator | None = None
    with tempfile.TemporaryDirectory(prefix="icon_d2_") as tmp:
        tmpdir = Path(tmp)
        for variable, field in VARIABLES.items():
            urls = [_file_url(issue, run_hour, variable, lead) for lead in LEADS]
            targets = [tmpdir / url.rsplit("/", 1)[-1] for url in urls]
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(_download, urls, targets))
            stamps: list[pd.Timestamp] = []
            rows: dict[int, list[np.ndarray]] = {n: [] for n in CLUSTERS}
            step_type = ""
            for path in targets:
                values, times, step_type, lat, lon = _read_grib(path)
                path.unlink(missing_ok=True)
                if aggregator is None:
                    aggregator = _ClusterAggregator(lat, lon)
                for i, stamp in enumerate(times):
                    stamps.append(stamp)
                    for n in CLUSTERS:
                        rows[n].append(aggregator.means(values[i], n))
            index = pd.DatetimeIndex(stamps)
            order = np.argsort(index.values, kind="stable")
            index = index[order]
            for n in CLUSTERS:
                matrix = np.vstack(rows[n])[order]
                table = pd.DataFrame(matrix, index=index).groupby(level=0).mean()
                ts, matrix = pd.DatetimeIndex(table.index), table.to_numpy()
                if any(kind in step_type for kind in ("avg", "acc", "mean")):
                    matrix = np.apply_along_axis(lambda y: compute_step_flux(ts, y), 0, matrix)
                result[n][field] = _delivery_slice(
                    field, ts, matrix, issue=issue, run_hour=run_hour, delivery=delivery, n=n
                )
            print(f"  ICON-D2 {issue} {run_hour}Z {variable}: ok", flush=True)
    return result


# --------------------------------------------------------------------------
# History store
# --------------------------------------------------------------------------
def stored_deliveries(run_hour: str) -> set[str]:
    path = icon_dir(CLUSTERS[0]) / "u10.parquet"
    if not path.is_file():
        return set()
    frame = pd.read_parquet(path, columns=["delivery_date", "run_hour"])
    return set(frame.loc[frame["run_hour"] == run_hour, "delivery_date"])


# Physical upper bounds for cluster-mean irradiance [W/m2].  Values above are
# artefacts of corrupt/missing raw steps (e.g. Eiser history, delivery
# 2026-09-15 08:00: 1,748 W/m2) and are set to NaN.
SOLAR_MAX = {"ASWDIR_S": 1100.0, "ASWDIFD_S": 700.0}


def sanitize(field: str, frame: pd.DataFrame) -> pd.DataFrame:
    limit = SOLAR_MAX.get(field)
    if limit is None:
        return frame
    columns = [c for c in frame.columns if c.startswith("cluster_")]
    bad = frame[columns] > limit
    if bad.any().any():
        rows = frame.loc[bad.any(axis=1), ["delivery_date", "timestamp"]]
        print(f"  {field}: {len(rows)} implausible value row(s) set to NaN: "
              f"{', '.join(f'{d} {t:%H:%M}Z' for d, t in rows.itertuples(index=False))}", flush=True)
        frame = frame.copy()
        frame[columns] = frame[columns].mask(bad)
    return frame


def append(result: dict[int, dict[str, pd.DataFrame]]) -> None:
    for n, fields in result.items():
        for field, frame in fields.items():
            upsert(icon_dir(n) / f"{field}.parquet", sanitize(field, frame), KEYS)


def import_eiser_history(eiser_root: Path) -> None:
    """Copy Eiser's consolidated ICON-D2 histories (data/icon/c*/) into this store."""
    for n in CLUSTERS:
        source_dir = Path(eiser_root) / "data" / "icon" / f"c{n}"
        for field in VARIABLES.values():
            source = source_dir / f"{field}.parquet"
            if not source.is_file():
                raise FileNotFoundError(source)
            frame = sanitize(field, pd.read_parquet(source))
            target = icon_dir(n) / f"{field}.parquet"
            if target.is_file():
                upsert(target, frame, KEYS)
            else:
                write_parquet(frame.sort_values(KEYS).reset_index(drop=True), target)
        print(f"  imported Eiser ICON-D2 history C={n}", flush=True)


# Runs issued on D-1 before the 12:00 cut-off.  Each covers the whole local
# delivery day D (48 h leads); later runs (12-21Z) come after the cut-off.
RUN_HOURS = ("00", "03", "06", "09")


def update(run_hours=RUN_HOURS) -> list[str]:
    """Fetch every published run that is not yet stored.

    DWD keeps only the newest run per run hour (~24 h), so this must run at
    least once a day; every 3 h picks up each run shortly after release.
    A run that is still being uploaded fails validation and is retried on
    the next call.
    """
    done, failed = [], []
    for run_hour in run_hours:
        have = stored_deliveries(run_hour)
        try:
            issues = available_issue_dates(run_hour)
        except requests.RequestException as exc:
            failed.append(f"{run_hour}Z listing: {exc}")
            continue
        for issue in issues:
            delivery = (issue + timedelta(days=1)).isoformat()
            if delivery in have:
                continue
            print(f"ICON-D2 run {issue} {run_hour}Z -> delivery {delivery}", flush=True)
            try:
                append(process_run(issue, run_hour))
                done.append(f"{delivery}/{run_hour}Z")
            except (RuntimeError, OSError, ValueError) as exc:
                failed.append(f"{issue} {run_hour}Z: {exc}")
    for message in failed:
        print(f"  ICON-D2 not stored (retry next call): {message}", flush=True)
    return done
