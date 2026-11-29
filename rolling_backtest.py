#!/usr/bin/env python3
"""Rolling (walk-forward) backtest: retrain every day, as in live operation.

For every cut-off ``D-k HH:00`` and every test delivery day D:
  * training days = the ``--window`` newest delivery days whose prices were
    known at the cut-off, i.e. D-k-window+1 .. D-k (prices of day X are
    published on X-1 ~13:00);
  * actual wind/PV generation (first LightGBM stage) only up to D-k-1;
  * all features of training and test days are built with the same as-of
    rule (``modeling.features``), so training sees what live operation sees.

    python rolling_backtest.py                                # last 14 days, 50-day window
    python rolling_backtest.py --test-start 2026-11-16 --test-end 2026-11-29 --window 50

Outputs (git-ignored): data/backtest/rolling_predictions.parquet,
rolling_metrics.csv, rolling_availability.csv.  Nothing is submitted.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from data_pipeline.config import DATA_ROOT
from modeling import features
from modeling.cutoffs import CUTOFFS
from modeling.models import GEN, Lear, LightGBM2Stage

OUT = DATA_ROOT / "backtest"
MODELS = ("naive_last", "lear", "lightgbm_2stage", "ensemble")


def rmse(e) -> float:
    return float(np.sqrt(np.nanmean(np.square(e))))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test-start", default="2026-11-16")
    parser.add_argument("--test-end", default="2026-11-29")
    parser.add_argument("--window", type=int, default=50, help="training days")
    parser.add_argument("--clusters", type=int, default=5)
    parser.add_argument("--cutoffs", default=",".join(c.name for c in CUTOFFS))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    test_days = pd.date_range(args.test_start, args.test_end, freq="D")
    first = test_days[0] - pd.Timedelta(days=3 + args.window)
    wanted = set(args.cutoffs.split(","))
    predictions, availability = [], []

    for cutoff in (c for c in CUTOFFS if c.name in wanted):
        began = time.time()
        fs = features.build(cutoff, args.clusters, first, test_days[-1])
        features.check_no_lookahead(fs, cutoff)
        rows, k = fs.rows, cutoff.days_ahead
        for day in test_days:
            last_known = day - pd.Timedelta(days=k)
            window_start = last_known - pd.Timedelta(days=args.window - 1)
            train = rows[(rows["day"] >= window_start) & (rows["day"] <= last_known)].copy()
            train.loc[train["day"] >= last_known, list(GEN)] = np.nan   # generation of D-k not complete yet
            test = rows[rows["day"] == day]

            pred = pd.DataFrame({"cutoff": cutoff.name, "day": day, "y": test["y"], "naive_last": test["p_last"]})
            pred["lear"] = Lear().fit(train, fs.days).predict(test, fs.days)
            lgbm = LightGBM2Stage().fit(train, fs.days)
            pred["lightgbm_2stage"] = lgbm.predict(test, fs.days)
            pred["ensemble"] = pred[["lear", "lightgbm_2stage"]].mean(axis=1)
            predictions.append(pred)

            meta = fs.meta.loc[day]
            availability.append({
                "cutoff": cutoff.name, "day": day.date(), "cutoff_time": meta["cutoff"],
                "train_days": f"{window_start.date()} .. {last_known.date()}",
                "icon_run": meta["icon_issue"], "ecmwf_run": meta["ecmwf_issue"],
                "load": meta["load_source"], "newest_price_day": meta["price_last_day"].date(),
                "fuel_close": meta["fuel_date"].date(),
                "generation_until": (last_known - pd.Timedelta(days=1)).date(),
            })
        part = pd.concat([p for p in predictions if p["cutoff"].iloc[0] == cutoff.name])
        scores = "  ".join(f"{m} {rmse(part[m] - part['y']):6.2f}" for m in MODELS)
        print(f"{cutoff.name}  RMSE  {scores}   ({time.time() - began:4.0f} s)", flush=True)
        print("   top 2-stage features (last day):",
              ", ".join(f"{name} {share:.0%}" for name, share in lgbm.importance(6).items()), flush=True)

    result = pd.concat(predictions)
    result.to_parquet(OUT / "rolling_predictions.parquet")
    pd.DataFrame(availability).to_csv(OUT / "rolling_availability.csv", index=False)
    table = pd.DataFrame({
        m: result.groupby("cutoff").apply(lambda d, m=m: rmse(d[m] - d["y"])) for m in MODELS
    })
    table.loc["mean"] = table.mean()
    table.to_csv(OUT / "rolling_metrics.csv")
    print(f"\nTest RMSE [EUR/MWh], test days {test_days[0].date()} .. {test_days[-1].date()}, "
          f"window {args.window} days, C={args.clusters}")
    print(table.round(2).to_string())


if __name__ == "__main__":
    main()
