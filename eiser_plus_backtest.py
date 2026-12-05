#!/usr/bin/env python3
"""Rolling backtest of the operational linear model (``EiserPlus``) against the
extended Eiser model, all 8 cut-offs, incl. the operational 12:00 rule
(final = mean of model and EXAA 10:15 price).  Nothing is submitted.

    python eiser_plus_backtest.py --test-start 2026-11-21 --test-end 2026-12-04
"""

from __future__ import annotations

import argparse
import time
import warnings

import numpy as np
import pandas as pd

from data_pipeline.config import DATA_ROOT
from modeling import features
from modeling.cutoffs import CUTOFFS
from modeling.eiser_plus import EiserPlus
from modeling.linear import LinearEiser

OUT = DATA_ROOT / "backtest"
WINDOW = 56


def rmse(e) -> float:
    return float(np.sqrt(np.nanmean(np.square(e))))


def main() -> None:
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-start", default="2026-11-21")
    parser.add_argument("--test-end", default="2026-12-04")
    parser.add_argument("--window", type=int, default=56)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    test_days = pd.date_range(args.test_start, args.test_end, freq="D")
    WINDOW = args.window
    first = test_days[0] - pd.Timedelta(days=3 + WINDOW)
    preds, secs = [], []
    for cutoff in CUTOFFS:
        began = time.time()
        fs = features.build(cutoff, 5, first, test_days[-1], weather="newest")
        features.check_no_lookahead(fs, cutoff)
        rows = fs.rows
        for day in test_days:
            last_known = day - pd.Timedelta(days=cutoff.days_ahead)
            train = rows[rows["day"].between(last_known - pd.Timedelta(days=WINDOW - 1), last_known)]
            test = rows[rows["day"] == day]
            p = pd.DataFrame({"cutoff": cutoff.name, "day": day, "y": test["y"],
                              "naive_last": test["p_last"], "exaa": test["p_exaa"]})
            p["eiser_ext"] = LinearEiser(("fuel", "balancing", "exaa", "merit")).fit(train, fs.days).predict(test, fs.days)
            t = time.time()
            p["eiser_plus"] = EiserPlus().fit(train, fs.days).predict(test, fs.days)
            secs.append(time.time() - t)
            preds.append(p)
        part = pd.concat([x for x in preds if x["cutoff"].iloc[0] == cutoff.name])
        print(f"{cutoff.name}  " + "  ".join(f"{m} {rmse(part[m] - part['y']):5.1f}"
                                             for m in ["naive_last", "eiser_ext", "eiser_plus"])
              + f"  ({time.time() - began:.0f} s)", flush=True)
    r = pd.concat(preds)
    r.to_parquet(OUT / f"eiser_plus{args.tag}_predictions.parquet")
    models = ["naive_last", "eiser_ext", "eiser_plus"]
    t = pd.DataFrame({m: r.groupby("cutoff", sort=False)[["y", m]].apply(lambda d, m=m: rmse(d[m] - d["y"]))
                      for m in models})
    t.loc["mean"] = t.mean()
    print(t.round(1).to_string())
    spike = pd.Timestamp("2026-12-03")
    q = r[r["day"] != spike]
    t2 = pd.DataFrame({m: q.groupby("cutoff", sort=False)[["y", m]].apply(lambda d, m=m: rmse(d[m] - d["y"]))
                       for m in models})
    print("\nmean without 03.12.:", t2.mean().round(1).to_dict())
    last = r[r["cutoff"] == "D-1_1200"].copy()
    last["eiser_plus_blend"] = np.where(last["exaa"].notna(), (last["eiser_plus"] + last["exaa"]) / 2, last["eiser_plus"])
    for label, d in (("all", last), ("w/o 03.12.", last[last["day"] != spike])):
        print(f"D-1 12:00 {label}: " + "  ".join(f"{m} {rmse(d[m] - d['y']):.1f}"
                                                for m in ["exaa", "eiser_ext", "eiser_plus", "eiser_plus_blend"]))
    print(f"\nEiserPlus fit+predict: mean {np.mean(secs):.1f} s, max {np.max(secs):.1f} s")


if __name__ == "__main__":
    main()
