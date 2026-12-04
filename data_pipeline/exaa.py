"""EXAA (Energy Exchange Austria) day-ahead auction results.

EXAA runs its own day-ahead auction at **10:15** (CET/CEST) on D-1, i.e.
*before* the 12:00 SDAC/EPEX auction closes, for the DE and AT areas
(15-min, hourly and block products; "grey" and "green" power).  Its prices
are the earliest market signal for day D -> feature for the D-1 11:00 and
12:00 cut-offs (results are online a few minutes after 10:15; ``fetched_at``
keeps the first download time, so the real availability is logged).
The 12:00 "market_coupling" auction results are stored too (cross-check /
lags only - they come after every cut-off).

Sources:
* the public JSON behind https://www.exaa.at/en/marketdata/trading-results/
  (``/data/trading-results``): only the **two newest delivery days**, all
  auctions / markets / resolutions, ``fetched_at`` = first download time.
  Called on every update run (:func:`update`).
* **History**: ENTSO-E Transparency, day-ahead prices DE-LU with
  ``classificationSequence = 2`` (:func:`update_history`).  This is the EXAA
  10:15 auction, DE, grey power, 15 min - verified identical (max. abs.
  difference 0.00 EUR/MWh on 2026-12-01..04) to the exaa.at values; sequence 1
  is the SDAC 12:00 coupling price.  Available back to at least 2019.  These
  rows get ``source = "entsoe_seq2"`` and no ``fetched_at``; exaa.at rows are
  never overwritten by them.  Real availability: results ~10:20 D-1.

-> ``data/market/exaa.parquet``: ``timestamp`` (UTC interval start), ``date``
(local delivery day), ``auction`` (grey / green / market_coupling),
``market`` (DE / AT), ``resolution`` (15min / 60min), ``product``,
``price`` [EUR/MWh], ``volume`` [MW], ``auction_day``, ``fetched_at``.
Blocks (base, peak, ...) -> ``data/market/exaa_blocks.parquet``.
"""

from __future__ import annotations

import fcntl
import time

import pandas as pd
import requests

from data_pipeline.config import ENTSOE_AREA, MARKET_DIR, TIMEZONE, env_value
from data_pipeline.store import read_parquet, upsert, write_parquet

URL = "https://www.exaa.at/data/trading-results"
HEADERS = {"User-Agent": "Mozilla/5.0 (energy-arena-seminar-data-pipeline)"}
PATH = MARKET_DIR / "exaa.parquet"
BLOCK_PATH = MARKET_DIR / "exaa_blocks.parquet"
MARKETS = ("DE", "AT")
AUCTIONS = ("grey", "green", "market_coupling")
RESOLUTION = {"q": ("15min", 15), "h": ("60min", 60)}
KEYS = ["timestamp", "auction", "market", "resolution"]
HISTORY_START = pd.Timestamp("2019-01-01")
BLOCK_KEYS = ["date", "auction", "market", "product"]


def _get(params: dict | None = None):
    for attempt in range(4):
        try:
            response = requests.get(URL, params=params, headers=HEADERS, timeout=60)
            if response.status_code == 200:
                return response.json() if response.content.strip() else None
        except (requests.RequestException, ValueError):
            pass
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"exaa.at {params}: no valid answer")


def _num(item: dict, *names) -> float:
    for name in names:
        if item.get(name) is not None:
            return float(item[name])
    return float("nan")


def _parse(day: str, auction: str, market: str, payload: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    midnight = pd.Timestamp(day).tz_localize(TIMEZONE).tz_convert("UTC")
    auction_day = pd.Timestamp(payload["auction_day"])
    frames = []
    for key, (resolution, minutes) in RESOLUTION.items():
        items = payload["data"].get(key) or []
        # products come in delivery order; position = elapsed time (23/25-h days at DST)
        frames.append(pd.DataFrame({
            "timestamp": [midnight + pd.Timedelta(minutes=minutes * i) for i in range(len(items))],
            "date": pd.Timestamp(day), "auction": auction, "market": market, "resolution": resolution,
            "product": [str(x.get("Product")) for x in items],
            "price": [_num(x, "Price") for x in items],
            "volume": [_num(x, "TotalVol", "Volume") for x in items],
            "auction_day": auction_day,
        }))
    blocks = payload["data"].get("b") or []
    block_frame = pd.DataFrame({
        "date": pd.Timestamp(day), "auction": auction, "market": market,
        "product": [str(x.get("Product")) for x in blocks],
        "product_text": [str(x.get("ProductText")) for x in blocks],
        "price": [_num(x, "Price") for x in blocks],
        "auction_day": auction_day,
    })
    return pd.concat(frames, ignore_index=True), block_frame


def _keep_first_fetch(path, frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    existing = read_parquet(path)
    if existing is None or existing.empty:
        return frame
    first = existing[[*keys, "fetched_at"]].rename(columns={"fetched_at": "first"})
    merged = frame.merge(first, on=keys, how="left")
    merged["fetched_at"] = merged["first"].fillna(merged["fetched_at"])
    return merged.drop(columns="first")


def update() -> int:
    """Fetch every delivery day EXAA currently publishes (today and, after
    ~10:15, tomorrow) for all markets and auctions."""
    MARKET_DIR.mkdir(parents=True, exist_ok=True)
    with open(MARKET_DIR / ".exaa.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)          # full run and EXAA-only run may overlap
        return _update()


def _update() -> int:
    index = _get() or {}
    days = index.get("days", [])
    markets = [m for m in MARKETS if m in index.get("regions", MARKETS)]
    now = pd.Timestamp.now(tz="UTC").floor("s")
    rows, blocks = [], []
    for day in days:
        for auction in AUCTIONS:
            for market in markets:
                payload = _get({"delivery_day": day, "market": market, "auction": auction})
                if payload and payload.get("data"):
                    parsed, block = _parse(day, auction, market, payload)
                    rows.append(parsed), blocks.append(block)
                time.sleep(0.3)
    if not rows:
        print("  EXAA: nothing published", flush=True)
        return 0
    frame = pd.concat(rows, ignore_index=True).dropna(subset=["price"]).assign(fetched_at=now, source="exaa.at")
    upsert(PATH, _keep_first_fetch(PATH, frame, KEYS), KEYS)
    block = pd.concat(blocks, ignore_index=True).assign(fetched_at=now)
    if not block.empty:
        upsert(BLOCK_PATH, _keep_first_fetch(BLOCK_PATH, block, BLOCK_KEYS), BLOCK_KEYS)
    summary = frame.groupby(["date", "auction"]).size().unstack(fill_value=0)
    print(f"  EXAA: delivery days {', '.join(days)}\n{summary.to_string()}", flush=True)
    return len(frame)


def update_history(start: pd.Timestamp | None = None) -> int:
    """EXAA 10:15 DE grey 15-min prices from ENTSO-E (sequence 2).

    Default start: 7 days before the newest ENTSO-E row (resume), or
    ``HISTORY_START`` for an empty store.  Fills only timestamps without an
    exaa.at row."""
    from entsoe import EntsoeRawClient
    from entsoe.parsers import parse_prices

    key = env_value("ENTSOE_API_KEY")
    if not key:
        raise RuntimeError("ENTSOE_API_KEY missing in .env")
    client = EntsoeRawClient(api_key=key, timeout=90, retry_count=3, retry_delay=10)
    existing = read_parquet(PATH)
    if start is None:
        ours = existing[existing.get("source", pd.Series(dtype=str)) == "entsoe_seq2"] if existing is not None else None
        start = (HISTORY_START if ours is None or ours.empty
                 else ours["date"].max() - pd.Timedelta(days=7))
    end = pd.Timestamp.now(tz=TIMEZONE).normalize().tz_localize(None) + pd.Timedelta(days=2)
    parts, current = [], pd.Timestamp(start).normalize()
    while current < end:
        stop = min(current + pd.Timedelta(days=90), end)
        try:
            xml = client.query_day_ahead_prices(ENTSOE_AREA, start=current.tz_localize(TIMEZONE),
                                                end=stop.tz_localize(TIMEZONE), sequence=2)
            series = parse_prices(xml).get("15min")
            if series is not None and len(series):
                parts.append(series)
            print(f"  EXAA history (ENTSO-E seq 2) {current.date()} .. {stop.date()}: "
                  f"{0 if series is None else len(series)} values", flush=True)
        except Exception as exc:          # NoMatchingDataError, timeouts
            print(f"  EXAA history {current.date()} .. {stop.date()}: {type(exc).__name__}", flush=True)
        current = stop
    if not parts:
        return 0
    series = pd.concat(parts).sort_index()
    series = series[~series.index.duplicated(keep="last")]
    stamps = series.index.tz_convert("UTC")
    local_day = series.index.tz_convert(TIMEZONE).tz_localize(None).normalize()
    frame = pd.DataFrame({
        "timestamp": stamps, "date": local_day.astype("datetime64[ms]"), "auction": "grey", "market": "DE",
        "resolution": "15min", "product": None, "price": series.to_numpy(dtype=float), "volume": float("nan"),
        "auction_day": (local_day - pd.Timedelta(days=1)).astype("datetime64[ms]"),
        "fetched_at": pd.NaT, "source": "entsoe_seq2",
    })
    frame["fetched_at"] = pd.to_datetime(frame["fetched_at"], utc=True)
    MARKET_DIR.mkdir(parents=True, exist_ok=True)
    with open(MARKET_DIR / ".exaa.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        existing = read_parquet(PATH)
        if existing is not None and not existing.empty:
            if "source" not in existing.columns:      # rows from before the history import
                write_parquet(existing.assign(source="exaa.at"), PATH)
                existing = read_parquet(PATH)
            known = existing[existing["source"] != "entsoe_seq2"].set_index(KEYS).index
            frame = frame[~frame.set_index(KEYS).index.isin(known)]
        upsert(PATH, frame, KEYS)
    return len(frame)
