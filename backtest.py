#!/usr/bin/env python3
"""Backtest LEAR and LightGBM for all 8 submission cut-offs.

Chronological split of the delivery days: first 70 % train, last 30 % test
(same days for every cut-off).  Each cut-off gets its own feature table with
only the data available at that cut-off (``modeling.features``) and its own
trained models.  Baselines: price of the newest known day (same MTU) and of
D-7.

    python backtest.py                       # C=5 and C=25, default period
    python backtest.py --clusters 5 --start 2026-06-18 --end 2026-11-29

Outputs in ``data/backtest/`` (git-ignored): predictions_c<C>.parquet,
metrics.csv.  Nothing is submitted.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from data_pipeline.config import DATA_ROOT
from modeling import features
from modeling.cutoffs import CUTOFFS
from modeling.models import Lear, LightGBM

OUT = DATA_ROOT / "backtest"


def rmse(e) -> float:
    return float(np.sqrt(np.nanmean(np.square(e))))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clusters", default="5,25")
    parser.add_argument("--start", default="2026-06-18", help="first delivery day (ICON Open-Meteo + ECMWF for D-3)")
    parser.add_argument("--end", default="2026-11-29", help="last delivery day with known prices")
    parser.add_argument("--train-share", type=float, default=0.7)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    days = pd.date_range(args.start, args.end, freq="D")
    split = days[int(len(days) * args.train_share)]
    print(f"train {days[0].date()} .. {(split - pd.Timedelta(days=1)).date()}  |  "
          f"test {split.date()} .. {days[-1].date()}")

    metrics = []
    for n in (int(c) for c in args.clusters.split(",")):
        predictions = []
        for cutoff in CUTOFFS:
            began = time.time()
            fs = features.build(cutoff, n, days[0], days[-1])
            features.check_no_lookahead(fs, cutoff)
            train_rows = fs.rows[fs.rows["day"] < split]
            test_rows = fs.rows[fs.rows["day"] >= split]
            pred = pd.DataFrame({"y": test_rows["y"], "day": test_rows["day"],
                                 "naive_last": test_rows["p_last"], "naive_week": test_rows["p_week"]})
            lgbm = LightGBM().fit(train_rows, fs.days)
            pred["lightgbm"] = lgbm.predict(test_rows, fs.days)
            pred["lear"] = Lear().fit(train_rows, fs.days).predict(test_rows, fs.days)
            pred["cutoff"], pred["clusters"] = cutoff.name, n
            predictions.append(pred)

            row = {"clusters": n, "cutoff": cutoff.name, "test_days": pred["day"].nunique(),
                   "icon_runs": fs.meta["icon_issue"].dt.hour.value_counts().to_dict() if cutoff.uses_icon else {},
                   "load": fs.meta["load_source"].iloc[-1]}
            for model in ("naive_last", "naive_week", "lear", "lightgbm"):
                error = pred[model] - pred["y"]
                row[f"rmse_{model}"] = rmse(error)
                row[f"mae_{model}"] = float(np.nanmean(np.abs(error)))
            metrics.append(row)
            print(f"C={n:<2d} {cutoff.name}  RMSE naive {row['rmse_naive_last']:6.2f}  "
                  f"LEAR {row['rmse_lear']:6.2f}  LightGBM {row['rmse_lightgbm']:6.2f}  "
                  f"({time.time() - began:4.0f} s, {lgbm.n_trees} trees)", flush=True)
            if cutoff.name in ("D-3_1200", "D-1_1200"):
                print("   top LightGBM features:", ", ".join(f"{k} {v:.0%}" for k, v in lgbm.importance(6).items()))
        pd.concat(predictions).to_parquet(OUT / f"predictions_c{n}.parquet")

    table = pd.DataFrame(metrics)
    table.to_csv(OUT / "metrics.csv", index=False)
    print("\nTest RMSE [EUR/MWh]")
    print(table.pivot_table(index="cutoff", columns="clusters",
                            values=["rmse_naive_last", "rmse_lear", "rmse_lightgbm"]).round(2).to_string())


if __name__ == "__main__":
    main()
