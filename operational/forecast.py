"""Live forecasts of the two operational models, with data fallbacks.

Models
    lgb_long    two-stage LightGBM with engineered features (``modeling.gbm``),
                expanding window from 2025-10-01 (ICON proxy only in training days)
    eiser_plus  extended Eiser LEAR + recency weights, price level, hub wind^3
                (``modeling.eiser_plus``), 90-day window, recency-weighted

Inputs are built by ``modeling.features`` as of the cut-off (minus 15 min):
newest ICON-D2 / ECMWF run published by then, load forecast only from D-1
11:00, EXAA only at D-1 12:00, prices up to D-k, fuel of the day before.

Fallbacks for stale inputs of the target day ("leave out or use the latest
value"):
* weather: the newest run *available* is used automatically (older run if a
  new one is missing; ECMWF fills ICON gaps); no weather at all -> error ->
  caller falls back.
* load forecast missing at 11:00 / 12:00 -> actual load of D-7 (as earlier slots).
* fuel / control reserve prices / load NaN -> latest earlier value (same MTU).
* EXAA missing at 12:00 -> model alone (no blend); the model is then run as of
  the D-1 11:00 information set, so it never sees an EXAA column it was
  trained with but that is empty now.
* hub-height wind missing -> estimated from 10 m wind (EiserPlus).

``naive`` = price profile of D-k (``Tagesprofil vom letzten Mal``); for D-7 that
is the same weekday one week earlier.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from modeling import features
from modeling.cutoffs import Cutoff

TRAIN_START = pd.Timestamp("2025-10-01")
EISER_WINDOW = 90
PRICE_FLOOR, PRICE_CAP = -500.0, 4000.0          # SDAC harmonised price limits
DAY_FILL = ("ttf", "eua", "gas_cost", "ttf_chg7")
MTU_FILL_PREFIX = ("bal_",)
MODELS = ("lgb_long", "eiser_plus")


class ForecastError(RuntimeError):
    pass


def stamps_and_mtu(day: pd.Timestamp):
    stamps = features.quarter_hours(day)
    _, mtu = features._local_day_mtu(stamps)
    return stamps, np.asarray(mtu)


def _fill_latest(rows: pd.DataFrame, day: pd.Timestamp) -> list[str]:
    """Fill NaN inputs of the target day with the latest earlier value."""
    filled = []
    target = rows["day"] == day
    earlier = rows[rows["day"] < day]
    for col in [c for c in DAY_FILL if c in rows.columns]:
        if rows.loc[target, col].isna().any():
            history = earlier[col].dropna()
            if len(history):
                rows.loc[target, col] = rows.loc[target, col].fillna(history.iloc[-1])
                filled.append(col)
    mtu_cols = [c for c in rows.columns if c.startswith(MTU_FILL_PREFIX)] + ["load"]
    for col in mtu_cols:
        missing = target & rows[col].isna()
        if missing.any():
            last = earlier.dropna(subset=[col]).groupby("mtu")[col].last()
            rows.loc[missing, col] = rows.loc[missing, "mtu"].map(last)
            filled.append(col)
    return filled


def _check_weather(test: pd.DataFrame) -> None:
    ws = test[[c for c in test.columns if c.startswith("ws_cluster_")]]
    if ws.isna().all().all() or ws.isna().mean().mean() > 0.5:
        raise ForecastError("no usable weather forecast for the target day")


def model_forecast(model: str, cutoff: Cutoff, day: pd.Timestamp) -> tuple[pd.Series, dict]:
    """Forecast of ``model`` for delivery ``day`` as of ``cutoff`` (index = UTC stamps)."""
    k = cutoff.days_ahead
    last_known = day - pd.Timedelta(days=k)
    if model == "lgb_long":
        fs = features.build(cutoff, 5, TRAIN_START, day, weather="newest", icon_proxy=True)
    elif model == "eiser_plus":
        fs = features.build(cutoff, 5, last_known - pd.Timedelta(days=EISER_WINDOW + 2), day, weather="newest")
    else:
        raise ValueError(model)
    features.check_no_lookahead(fs, cutoff)
    rows, meta = fs.rows.copy(), fs.meta.loc[day]
    if bool(meta.get("icon_proxy", False)):
        raise ForecastError("proxy weather selected for the target day")
    filled = _fill_latest(rows, day)
    test = rows[rows["day"] == day]
    _check_weather(test)
    if model == "lgb_long":
        from modeling.gbm import GBM, GEN

        train = rows[rows["day"] <= last_known].copy()
        train.loc[train["day"] >= last_known, list(GEN)] = np.nan
        pred = GBM("two_stage_fe").fit(train).predict(test)
        n_train = train["day"].nunique()
    else:
        from modeling.eiser_plus import EiserPlus

        train = rows[rows["day"].between(last_known - pd.Timedelta(days=EISER_WINDOW - 1), last_known)]
        pred = EiserPlus().fit(train, fs.days).predict(test, fs.days)
        n_train = train["day"].nunique()
    info = {
        "model": model, "cutoff": cutoff.name, "train_days": int(n_train),
        "icon_run": str(meta.get("icon_issue")), "ecmwf_run": str(meta.get("ecmwf_issue")),
        "hub_source": meta.get("hub_source"), "load_source": meta.get("load_source"),
        "price_last_day": str(pd.Timestamp(meta["price_last_day"]).date()),
        "fuel_date": str(pd.Timestamp(meta["fuel_date"]).date()), "exaa_used": bool(meta.get("exaa_used")),
        "filled_with_latest": filled,
    }
    return pred, info


def naive(day: pd.Timestamp, k: int) -> tuple[pd.Series, dict]:
    """Price profile of the newest known day D-k (falls back up to 7 days)."""
    pmat = features._price_matrix()
    stamps, mtu = stamps_and_mtu(day)
    for back in range(8):
        ref = day - pd.Timedelta(days=k + back)
        if ref in pmat.index and np.isfinite(pmat.loc[ref].to_numpy()[mtu]).all():
            return pd.Series(pmat.loc[ref].to_numpy()[mtu], index=stamps), {"model": "naive", "reference_day": str(ref.date())}
    raise ForecastError("no complete price day in the last week for the naive forecast")


def exaa(day: pd.Timestamp) -> pd.Series | None:
    """EXAA 10:15 DE price of ``day`` (None if not (completely) published)."""
    features._exaa_matrix.cache_clear()
    matrix = features._exaa_matrix()
    if day not in matrix.index:
        return None
    stamps, mtu = stamps_and_mtu(day)
    values = matrix.loc[day].to_numpy()[mtu]
    return pd.Series(values, index=stamps) if np.isfinite(values).all() else None


def finalize(values: pd.Series, day: pd.Timestamp) -> list[float]:
    """Sanity checks -> list in delivery order (92 / 96 / 100 values)."""
    stamps, _ = stamps_and_mtu(day)
    values = values.reindex(stamps)
    if len(values) != len(stamps) or not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ForecastError(f"forecast incomplete: {values.isna().sum()} of {len(stamps)} values missing")
    return [round(float(v), 2) for v in values.clip(PRICE_FLOOR, PRICE_CAP)]
