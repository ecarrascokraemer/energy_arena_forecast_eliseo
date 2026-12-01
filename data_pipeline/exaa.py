"""EXAA (Energy Exchange Austria) day-ahead auction results.

EXAA runs its own day-ahead auction at **10:15** (CET/CEST) on D-1, i.e.
*before* the 12:00 SDAC/EPEX auction closes, for the DE and AT areas
(15-min, hourly and block products; "grey" and "green" power).  Its prices
are the earliest market signal for day D -> feature for the D-1 11:00 and
12:00 cut-offs (results are online a few minutes after 10:15; ``fetched_at``
keeps the first download time, so the real availability is logged).
The 12:00 "market_coupling" auction results are stored too (cross-check /
lags only - they come after every cut-off).

Source: the public JSON behind https://www.exaa.at/en/marketdata/trading-results/
(``/data/trading-results``).  It only serves the **two newest delivery days**;
older history is sold by Wiener Börse (sFTP) and is not freely available
(the APG transparency stream ``EXAAD1P`` is the AT 12:00 coupling price, not
the 10:15 auction).  So the store grows from the first fetch on, and every
update run must call :func:`update` to keep it gap-free.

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

from data_pipeline.config import MARKET_DIR, TIMEZONE
from data_pipeline.store import read_parquet, upsert

URL = "https://www.exaa.at/data/trading-results"
HEADERS = {"User-Agent": "Mozilla/5.0 (energy-arena-seminar-data-pipeline)"}
PATH = MARKET_DIR / "exaa.parquet"
BLOCK_PATH = MARKET_DIR / "exaa_blocks.parquet"
MARKETS = ("DE", "AT")
AUCTIONS = ("grey", "green", "market_coupling")
RESOLUTION = {"q": ("15min", 15), "h": ("60min", 60)}
KEYS = ["timestamp", "auction", "market", "resolution"]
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
    frame = pd.concat(rows, ignore_index=True).dropna(subset=["price"]).assign(fetched_at=now)
    upsert(PATH, _keep_first_fetch(PATH, frame, KEYS), KEYS)
    block = pd.concat(blocks, ignore_index=True).assign(fetched_at=now)
    if not block.empty:
        upsert(BLOCK_PATH, _keep_first_fetch(BLOCK_PATH, block, BLOCK_KEYS), BLOCK_KEYS)
    summary = frame.groupby(["date", "auction"]).size().unstack(fill_value=0)
    print(f"  EXAA: delivery days {', '.join(days)}\n{summary.to_string()}", flush=True)
    return len(frame)
