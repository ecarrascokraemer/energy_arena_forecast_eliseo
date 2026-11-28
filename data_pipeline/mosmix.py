"""DWD MOSMIX_S station forecasts aggregated to the Eiser clusters.

MOSMIX is DWD's statistically post-processed point forecast (ICON + ECMWF
+ MOS).  MOSMIX_S is issued every hour (``MOSMIX_S_YYYYMMDDHH_240.kmz``,
~35 MB, ~5,600 stations, 240 h horizon, available ~40 min after issue).

Mapping to Eiser's variables:

- ``u10``, ``v10`` [m/s] from FF (10 m wind speed) and DD (direction):
  u = -FF*sin(DD), v = -FF*cos(DD)
- ``GHI`` [W/m2] from Rad1h (global irradiance, kJ/m2 over the past hour)
  / 3.6.  MOSMIX has no direct/diffuse split, so ASWDIR_S/ASWDIFD_S are not
  available; GHI corresponds to their sum.

Stations are assigned to the cluster of their nearest ICON-D2 grid point;
stations outside Germany + 50 km are dropped.  Cluster value = mean over
stations.  Timestamps are UTC; GHI is labelled with the interval *start*
(Rad1h at 13:00 -> 12:00), wind is instantaneous at the timestamp.

Output ``data/weather/mosmix_s/c*/<field>.parquet``:
``issue_time (UTC), timestamp (UTC), cluster_0..``.

NO HISTORY: DWD opendata keeps only the last ~48 hourly issues, and there is
no free public archive.  The history starts with the first ``update`` and
grows only if ``update`` runs at least once a day.
"""

from __future__ import annotations

import re
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from data_pipeline.clusters import aggregate_from_source, cluster_columns, cluster_for_points
from data_pipeline.config import CLUSTERS, mosmix_dir
from data_pipeline.store import existing_keys, upsert

URL = "https://opendata.dwd.de/weather/local_forecasts/mos/MOSMIX_S/all_stations/kml/"
ELEMENTS = ("FF", "DD", "Rad1h")
FIELDS = ("u10", "v10", "GHI")
MAX_LEAD_HOURS = 120          # enough for D-3 12:00 (needs <= ~85 h)
KEYS = ["issue_time", "timestamp"]

_NS = {
    "kml": "http://www.opengis.net/kml/2.2",
    "dwd": "https://opendata.dwd.de/weather/lib/pointforecast_dwd_extension_V1_0.xsd",
}


def available_issues() -> list[pd.Timestamp]:
    listing = requests.get(URL, timeout=60).text
    tokens = sorted(set(re.findall(r"MOSMIX_S_(\d{10})_240\.kmz", listing)))
    return [pd.Timestamp(datetime_token, tz="UTC") for datetime_token in
            (f"{t[:8]}T{t[8:]}00" for t in tokens)]


def _parse(kmz_path: Path):
    """Stream-parse the KML; return (timesteps, station meta, {element: array})."""
    timesteps: list[str] = []
    stations: list[tuple[str, float, float]] = []
    data: dict[str, list[np.ndarray]] = {e: [] for e in ELEMENTS}
    tag_step = f"{{{_NS['dwd']}}}TimeStep"
    tag_placemark = f"{{{_NS['kml']}}}Placemark"
    with zipfile.ZipFile(kmz_path) as archive:
        name = next(n for n in archive.namelist() if n.endswith(".kml"))
        with archive.open(name) as handle:
            for _, element in ET.iterparse(handle, events=("end",)):
                if element.tag == tag_step:
                    timesteps.append(element.text)
                elif element.tag == tag_placemark:
                    station = element.findtext("kml:name", namespaces=_NS)
                    coords = element.findtext("kml:Point/kml:coordinates", namespaces=_NS)
                    lon, lat = (float(x) for x in coords.split(",")[:2])
                    values = {}
                    for forecast in element.iter(f"{{{_NS['dwd']}}}Forecast"):
                        key = forecast.get(f"{{{_NS['dwd']}}}elementName")
                        if key in ELEMENTS:
                            text = forecast.findtext("dwd:value", namespaces=_NS)
                            values[key] = np.array(
                                [np.nan if v == "-" else float(v) for v in text.split()]
                            )
                    stations.append((station, lon, lat))
                    for key in ELEMENTS:
                        data[key].append(values.get(key, np.full(len(timesteps), np.nan)))
                    element.clear()
    index = pd.DatetimeIndex(pd.to_datetime(timesteps, utc=True))
    meta = pd.DataFrame(stations, columns=["station", "lon", "lat"])
    return index, meta, {k: np.vstack(v).T for k, v in data.items()}  # (time x station)


def _cluster_means(values: np.ndarray, labels: np.ndarray, n: int) -> np.ndarray:
    out = np.full((values.shape[0], n), np.nan)
    for cluster in range(n):
        members = values[:, labels == cluster]
        if members.shape[1]:
            with np.errstate(all="ignore"):
                out[:, cluster] = np.nanmean(members, axis=1)
    return out


def process_issue(issue: pd.Timestamp) -> dict[int, dict[str, pd.DataFrame]]:
    url = f"{URL}MOSMIX_S_{issue:%Y%m%d%H}_240.kmz"
    with tempfile.TemporaryDirectory(prefix="mosmix_") as tmp:
        path = Path(tmp) / "mosmix.kmz"
        with requests.get(url, stream=True, timeout=(15, 300)) as response:
            response.raise_for_status()
            with open(path, "wb") as handle:
                for chunk in response.iter_content(1 << 20):
                    handle.write(chunk)
        index, meta, raw = _parse(path)

    keep = index <= issue + pd.Timedelta(hours=MAX_LEAD_HOURS)
    ff, dd = raw["FF"][keep], np.radians(raw["DD"][keep])
    wind_index = index[keep]
    fields = {
        "u10": (wind_index, -ff * np.sin(dd)),
        "v10": (wind_index, -ff * np.cos(dd)),
        # Rad1h covers the previous hour -> label with the interval start
        "GHI": (wind_index - pd.Timedelta(hours=1), raw["Rad1h"][keep] / 3.6),
    }
    result: dict[int, dict[str, pd.DataFrame]] = {}
    for n in CLUSTERS:
        labels = cluster_for_points(meta["lon"], meta["lat"], n)
        result[n] = {}
        for field, (stamps, values) in fields.items():
            if n == 25 or (labels >= 0).sum() == 0:
                matrix = _cluster_means(values, labels, n)
            else:
                # station means per C=25 cluster first, then area-weighted
                # aggregation, so dense station areas do not dominate C=1/5
                fine = _cluster_means(values, cluster_for_points(meta["lon"], meta["lat"], 25), 25)
                matrix = aggregate_from_source(fine, 25, n)
            frame = pd.DataFrame(matrix.astype("float32"), columns=cluster_columns(n))
            frame.insert(0, "timestamp", stamps)
            frame.insert(0, "issue_time", issue)
            result[n][field] = frame
    n_in = int((cluster_for_points(meta["lon"], meta["lat"], 1) >= 0).sum())
    print(f"  MOSMIX_S {issue:%Y-%m-%d %H}Z: {n_in} stations in domain", flush=True)
    return result


def update(limit: int | None = None) -> list[str]:
    have = existing_keys(mosmix_dir(CLUSTERS[0]) / "u10.parquet", "issue_time")
    have = {pd.Timestamp(t) for t in have}
    todo = [t for t in available_issues() if t not in have]
    if limit is not None:
        todo = todo[-limit:]
    done = []
    for issue in todo:
        try:
            result = process_issue(issue)
        except (requests.RequestException, zipfile.BadZipFile, ET.ParseError) as exc:
            print(f"  MOSMIX_S {issue}: skipped ({exc})", flush=True)
            continue
        for n, fields in result.items():
            for field, frame in fields.items():
                upsert(mosmix_dir(n) / f"{field}.parquet", frame, KEYS)
        done.append(f"{issue:%Y-%m-%d %H}Z")
    return done
