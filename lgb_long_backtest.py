#!/usr/bin/env python3
"""Rolling backtest: two-stage LightGBM with the longest possible training history.

    lgb_long    ``GBM("two_stage_fe")`` (weather -> renewables -> residual load ->
                price, engineered merit-order features, fuel, balancing, EXAA
                features at D-1 12:00, load forecast at D-1 11:00 / 12:00),
                expanding window from TRAIN_START (2025-10-01: 15-min prices,
                control reserve data and ECMWF runs all start there) to D-k,
                i.e. incl. autumn / winter 2025/26.  D-1 weather before 2026-04
                (no ICON-D2 single runs) is the ICON ``previous_day1`` proxy -
                training days only (asserted).
    lgb_90d     same model, rolling 90-day window (reference)

All inputs as of the cut-off (``modeling.features`` + ``check_no_lookahead``);
actual generation of D-k is masked for stage 1.  Retrained for every test day
and cut-off.  Predictions -> data/backtest/lgb_long_predictions.parquet.
Nothing is submitted.

    python lgb_long_backtest.py --test-start 2026-11-23 --test-end 2026-11-29
"""

from __future__ import annotations

import argparse
import time
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd

from data_pipeline.config import DATA_ROOT
from modeling import features
from modeling.cutoffs import CUTOFFS
from modeling.gbm import GBM, GEN

OUT = DATA_ROOT / "backtest"
TRAIN_START = pd.Timestamp("2025-10-01")
MODELS = ["lgb_long", "lgb_90d"]


def rmse(e) -> float:
    return float(np.sqrt(np.nanmean(np.square(e))))


def main() -> None:
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test-start", default="2026-11-23")
    parser.add_argument("--test-end", default="2026-11-29")
    parser.add_argument("--clusters", type=int, default=5)
    parser.add_argument("--cutoffs", default=",".join(c.name for c in CUTOFFS))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    test_days = pd.date_range(args.test_start, args.test_end, freq="D")
    wanted = set(args.cutoffs.split(","))
    predictions, seconds, sizes, importances = [], defaultdict(list), [], []

    for cutoff in (c for c in CUTOFFS if c.name in wanted):
        began = time.time()
        k = cutoff.days_ahead
        fs = features.build(cutoff, args.clusters, TRAIN_START, test_days[-1], weather="newest", icon_proxy=True)
        features.check_no_lookahead(fs, cutoff)
        rows, proxy = fs.rows, fs.meta["icon_proxy"]
        for day in test_days:
            last_known = day - pd.Timedelta(days=k)
            assert not proxy.loc[day], f"{cutoff.name} {day.date()}: proxy weather in a test day"
            test = rows[rows["day"] == day]
            pred = pd.DataFrame({"cutoff": cutoff.name, "day": day, "y": test["y"],
                                 "naive_last": test["p_last"], "exaa": test["p_exaa"]})
            for name, start in (("lgb_long", TRAIN_START), ("lgb_90d", last_known - pd.Timedelta(days=89))):
                t = time.time()
                train = rows[rows["day"].between(start, last_known)].copy()
                assert train["day"].max() <= last_known
                if name == "lgb_90d":
                    assert not proxy.reindex(train["day"].unique()).any()
                train.loc[train["day"] >= last_known, list(GEN)] = np.nan   # D-k generation incomplete
                model = GBM("two_stage_fe").fit(train)
                pred[name] = model.predict(test).reindex(test.index)
                seconds[name].append(time.time() - t)
                if name == "lgb_long":
                    sizes.append(train["day"].nunique())
                    if day == test_days[-1]:
                        importances.append(model.importance(8).rename(cutoff.name))
            predictions.append(pred)
        part = pd.concat([p for p in predictions if p["cutoff"].iloc[0] == cutoff.name])
        print(f"{cutoff.name}  " + "  ".join(f"{m} {rmse(part[m] - part['y']):5.1f}"
                                             for m in ["naive_last", *MODELS])
              + f"   ({time.time() - began:4.0f} s)", flush=True)

    result = pd.concat(predictions)
    result.to_parquet(OUT / "lgb_long_predictions.parquet")
    t = pd.DataFrame({m: result.groupby("cutoff", sort=False)[["y", m]].apply(
        lambda d, m=m: rmse(d[m] - d["y"])) for m in ["naive_last", *MODELS]})
    t.loc["mean"] = t.mean()
    print(f"\nTest RMSE [EUR/MWh], {test_days[0].date()} .. {test_days[-1].date()}")
    print(t.round(1).to_string())
    print(f"\ntraining days lgb_long: {min(sizes)} .. {max(sizes)}")
    print("\nTraining + prediction time per fit (one cut-off, one test day) [s]:")
    for m, s in seconds.items():
        print(f"  {m:9s} mean {np.mean(s):6.1f}   max {np.max(s):6.1f}   total {np.sum(s) / 60:5.1f} min")
    print("\nfeature importance lgb_long (gain share, last test day):")
    for imp in importances:
        print(f"  {imp.name}: " + ", ".join(f"{i} {v:.0%}" for i, v in imp.items()))


if __name__ == "__main__":
    main()
