"""Control reserve (Regelleistung) auction results from regelleistung.net.

Source: the joint TSO platform regelleistung.net (data center, "Ergebnisse"),
public xlsx download per delivery day, no API key.  Germany only.

``capacity``  FCR, aFRR and mFRR capacity auctions per 4-h block and direction:
              average and marginal capacity price [EUR/MW per hour] and
              allocated volume [MW].  FCR (one symmetric product, EUR/MW per
              4-h block) is converted to EUR/MW per hour.  The auctions for day
              D close on D-1 (FCR 08:00, aFRR 09:00, mFRR 10:00) and their
              results are published on D-1 -> potential features for the later
              D-1 cut-offs.  ``fetched_at`` keeps the first download time so the
              real publication time becomes measurable.
              -> ``data/market/balancing/capacity.parquet``
``energy``    aFRR and mFRR balancing energy market per 15-min product and
              direction: min / average / marginal energy price [EUR/MWh] and
              offered capacity [MW].  Known only after delivery -> lags only.
              -> ``data/market/balancing/energy.parquet``

All timestamps UTC (interval start); ``date`` is the local delivery day.
"""

from __future__ import annotations

import io
import time
import warnings
from datetime import date, timedelta

import pandas as pd
import requests

from data_pipeline.config import MARKET_DIR, TIMEZONE
from data_pipeline.store import read_parquet, upsert

URL = "https://www.regelleistung.net/apps/cpp-publisher/api/v1/download/tenders/resultsoverview"
HEADERS = {"User-Agent": "energy-arena-seminar-data-pipeline"}
BALANCING_DIR = MARKET_DIR / "balancing"
CAPACITY_PATH = BALANCING_DIR / "capacity.parquet"
ENERGY_PATH = BALANCING_DIR / "energy.parquet"
HISTORY_START = date(2025, 10, 1)       # 15-min day-ahead market; --start for older history
REQUESTS = (("CAPACITY", "FCR"), ("CAPACITY", "aFRR"), ("CAPACITY", "mFRR"),
            ("ENERGY", "aFRR"), ("ENERGY", "mFRR"))


def _download(day: date, market: str, product: str) -> pd.DataFrame | None:
    params = {"date": day.isoformat(), "exportFormat": "xlsx", "market": market, "productTypes": product}
    for attempt in range(4):
        try:
            response = requests.get(URL, params=params, headers=HEADERS, timeout=60)
        except requests.RequestException:
            time.sleep(5 * (attempt + 1))
            continue
        if response.status_code == 200 and response.content[:2] == b"PK":     # xlsx = zip
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                frame = pd.read_excel(io.BytesIO(response.content))
            return frame if not frame.empty else None
        if response.status_code in (200, 204, 404):
            return None        # not (yet) published
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"regelleistung.net {market} {product} {day}: HTTP {response.status_code}")


def _col(frame: pd.DataFrame, *names):
    for name in names:
        if name in frame.columns:
            return pd.to_numeric(frame[name], errors="coerce")
    return pd.Series(float("nan"), index=frame.index)


def _block_start(day: date, product: str) -> pd.Timestamp:
    """'POS_08_12' / 'NEGPOS_08_12' -> UTC start of the local 4-h block."""
    start_hour = int(product.split("_")[-2])
    return (pd.Timestamp(day) + pd.Timedelta(hours=start_hour)).tz_localize(TIMEZONE).tz_convert("UTC")


def _capacity(day: date, product_type: str, raw: pd.DataFrame) -> pd.DataFrame:
    product = raw["PRODUCTNAME" if product_type == "FCR" else "PRODUCT"].astype(str)
    if product_type == "FCR":
        price = _col(raw, "GERMANY_SETTLEMENTCAPACITY_PRICE_[EUR/MW]") / 4.0     # per 4-h block -> per hour
        frame = pd.DataFrame({"price_avg": price, "price_marginal": price,
                              "volume_mw": _col(raw, "GERMANY_DEMAND_[MW]")})
    else:
        frame = pd.DataFrame({
            "price_avg": _col(raw, "GERMANY_AVERAGE_CAPACITY_PRICE_[(EUR/MW)/h]"),
            "price_marginal": _col(raw, "GERMANY_MARGINAL_CAPACITY_PRICE_[(EUR/MW)/h]"),
            "volume_mw": _col(raw, "GERMANY_ALLOCATED_VOLUME_[MW]", "GERMANY_SUM_OF_OFFERED_CAPACITY_[MW]"),
        })
    frame.insert(0, "direction", product.str.split("_").str[0].str.lower())
    frame.insert(0, "product_type", product_type)
    frame.insert(0, "block_start", [_block_start(day, p) for p in product])
    frame.insert(0, "date", pd.Timestamp(day))
    return frame


def _energy(day: date, product_type: str, raw: pd.DataFrame) -> pd.DataFrame:
    product = raw["PRODUCT"].astype(str)
    number = product.str.split("_").str[-1].astype(int)        # 1..92/96/100 by elapsed time
    start = pd.Timestamp(day).tz_localize(TIMEZONE).tz_convert("UTC")
    return pd.DataFrame({
        "timestamp": start + pd.to_timedelta((number - 1) * 15, unit="min"),
        "date": pd.Timestamp(day),
        "product_type": product_type,
        "direction": product.str.split("_").str[0].str.lower(),
        "price_min": _col(raw, "GERMANY_MIN_ENERGY_PRICE_[EUR/MWh]"),
        "price_avg": _col(raw, "GERMANY_AVERAGE_ENERGY_PRICE_[EUR/MWh]"),
        "price_marginal": _col(raw, "GERMANY_MARGINAL_ENERGY_PRICE_[EUR/MWh]"),
        "offered_mw": _col(raw, "GERMANY_SUM_OF_OFFERED_CAPACITY_[MW]"),
    })


def _resume(path, default: date) -> date:
    existing = read_parquet(path)
    if existing is None or existing.empty:
        return default
    return existing["date"].max().date() - timedelta(days=2)


def _keep_first_fetch(path, frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    existing = read_parquet(path)
    if existing is None or existing.empty or "fetched_at" not in existing:
        return frame
    first = existing[[*keys, "fetched_at"]].rename(columns={"fetched_at": "first"})
    merged = frame.merge(first, on=keys, how="left")
    merged["fetched_at"] = merged["first"].fillna(merged["fetched_at"])
    return merged.drop(columns="first")


def update(*, start: date | None = None, end: date | None = None) -> int:
    """Fetch delivery days ``start`` (default: resume) .. tomorrow."""
    begin = start or min(_resume(CAPACITY_PATH, HISTORY_START), _resume(ENERGY_PATH, HISTORY_START))
    stop = end or date.today() + timedelta(days=1)
    now = pd.Timestamp.now(tz="UTC").floor("min")
    capacity, energy, total = [], [], 0

    def flush():
        nonlocal total
        if capacity:
            frame = pd.concat(capacity, ignore_index=True).assign(fetched_at=now)
            keys = ["block_start", "product_type", "direction"]
            upsert(CAPACITY_PATH, _keep_first_fetch(CAPACITY_PATH, frame, keys), keys)
            total += len(frame)
        if energy:
            frame = pd.concat(energy, ignore_index=True)
            upsert(ENERGY_PATH, frame, ["timestamp", "product_type", "direction"])
            total += len(frame)
        capacity.clear(), energy.clear()

    day = begin
    while day <= stop:
        for market, product_type in REQUESTS:
            if market == "ENERGY" and day >= date.today():
                continue                     # energy prices exist only after delivery
            raw = _download(day, market, product_type)
            if raw is not None:
                (capacity if market == "CAPACITY" else energy).append(
                    (_capacity if market == "CAPACITY" else _energy)(day, product_type, raw))
            time.sleep(0.3)
        if day.day == 1 or day == stop:
            print(f"  regelleistung.net up to {day}", flush=True)
            flush()
        day += timedelta(days=1)
    flush()
    return total
