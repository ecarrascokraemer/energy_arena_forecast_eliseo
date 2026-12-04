#!/usr/bin/env python3
"""Rolling backtest of three candidate models, all 8 cut-offs, retrained daily.

    eiser_rev     revised Eiser LEAR: Lasso per MTU, asinh-VST, C=5 clusters,
                  + TTF / EUA / gas cost, control reserve prices, interaction
                  terms, EXAA (D-1 12:00), 10 m wind not transformed, newest
                  3-hourly weather run; window 56 days (Eiser d56)
    sarimax_en    same inputs; elastic net per MTU with exponential age weights
                  (half-life 21 d) + pooled ARMA(1,1) on the daily residuals
                  (``modeling.sarimax_en``); window 56 days.  Also reported
                  without the ARMA correction (``sarimax_en_noarma``,
                  same fit - diagnostic only)
    lgb_2s_fe     two-stage LightGBM (weather -> renewables -> residual load ->
                  price) with engineered merit-order features, fuel, balancing,
                  EXAA (D-1 12:00); window 90 days

As-of (``modeling.features``, checked by ``check_no_lookahead``): newest
weather run published before the cut-off - 15 min (ICON-D2 only for D-1,
ECMWF for D-2 / D-3), load forecast only at D-1 11:00 / 12:00, EXAA only at
D-1 12:00, prices up to D-k, fuel up to the day before the cut-off day,
balancing of the cut-off day; actual generation of D-k masked for stage 1.
Nothing is submitted.

    python three_model_backtest.py --test-start 2026-11-25 --test-end 2026-12-04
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
from modeling.linear import LinearEiser
from modeling.sarimax_en import SarimaxEN

OUT = DATA_ROOT / "backtest"
GROUPS = ("fuel", "balancing", "exaa", "interactions")
WINDOW = {"eiser_rev": 56, "sarimax_en": 56, "lgb_2s_fe": 90}
MODELS = ["eiser_rev", "sarimax_en", "sarimax_en_noarma", "lgb_2s_fe"]


def rmse(e) -> float:
    return float(np.sqrt(np.nanmean(np.square(e))))


def main() -> None:
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test-start", default="2026-11-25")
    parser.add_argument("--test-end", default="2026-12-04")
    parser.add_argument("--clusters", type=int, default=5)
    parser.add_argument("--cutoffs", default=",".join(c.name for c in CUTOFFS))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    test_days = pd.date_range(args.test_start, args.test_end, freq="D")
    first = test_days[0] - pd.Timedelta(days=3 + max(WINDOW.values()))
    wanted = set(args.cutoffs.split(","))
    predictions, seconds, arma = [], defaultdict(list), []

    for cutoff in (c for c in CUTOFFS if c.name in wanted):
        began = time.time()
        k = cutoff.days_ahead
        fs = features.build(cutoff, args.clusters, first, test_days[-1], weather="newest")
        features.check_no_lookahead(fs, cutoff)
        rows, days, proxy = fs.rows, fs.days, fs.meta["icon_proxy"]
        for day in test_days:
            last_known = day - pd.Timedelta(days=k)
            test = rows[rows["day"] == day]
            pred = pd.DataFrame({"cutoff": cutoff.name, "day": day, "y": test["y"],
                                 "naive_last": test["p_last"], "exaa": test["p_exaa"]})

            def window(name):
                inside = rows["day"].between(last_known - pd.Timedelta(days=WINDOW[name] - 1), last_known)
                train = rows[inside].copy()
                assert train["day"].max() <= last_known and not proxy.reindex(train["day"].unique()).any()
                return train

            t = time.time()
            pred["eiser_rev"] = LinearEiser(GROUPS).fit(window("eiser_rev"), days).predict(test, days)
            seconds["eiser_rev"].append(time.time() - t)

            t = time.time()
            sx = SarimaxEN(GROUPS).fit(window("sarimax_en"), days)
            pred["sarimax_en"] = sx.predict(test, days)
            seconds["sarimax_en"].append(time.time() - t)
            sx.arma = False
            pred["sarimax_en_noarma"] = sx.predict(test, days)
            arma.append({"cutoff": cutoff.name, "day": day, "phi": sx.phi, "theta": sx.theta})

            t = time.time()
            train = window("lgb_2s_fe")
            train.loc[train["day"] >= last_known, list(GEN)] = np.nan     # D-k generation incomplete
            pred["lgb_2s_fe"] = GBM("two_stage_fe").fit(train).predict(test)
            seconds["lgb_2s_fe"].append(time.time() - t)
            predictions.append(pred)
        part = pd.concat([p for p in predictions if p["cutoff"].iloc[0] == cutoff.name])
        scores = "  ".join(f"{m} {rmse(part[m] - part['y']):5.1f}" for m in ["naive_last", *MODELS])
        print(f"{cutoff.name}  {scores}   ({time.time() - began:4.0f} s)", flush=True)

    result = pd.concat(predictions)
    result.to_parquet(OUT / "three_models_predictions.parquet")
    models = ["naive_last", *MODELS]

    def table(frame):
        t = pd.DataFrame({m: frame.groupby("cutoff", sort=False)[["y", m]].apply(
            lambda d, m=m: rmse(d[m] - d["y"])) for m in models})
        t.loc["mean"] = t.mean()
        return t

    full = table(result)
    full.to_csv(OUT / "three_models_metrics.csv")
    print(f"\nTest RMSE [EUR/MWh], {test_days[0].date()} .. {test_days[-1].date()}")
    print(full.round(1).to_string())
    spike = result.groupby("day")["y"].max().idxmax()
    print(f"\nwithout the most extreme day ({spike.date()}):")
    print(table(result[result["day"] != spike]).round(1).to_string())
    print("\nRMSE per test day (mean over cut-offs):")
    daily = result.groupby(["day", "cutoff"]).apply(lambda d: pd.Series({m: rmse(d[m] - d["y"]) for m in models}))
    print(daily.groupby("day").mean().round(1).to_string())
    ex = result[result["exaa"].notna()]
    if len(ex):
        print(f"\nEXAA 10:15 alone as forecast at D-1 12:00: RMSE {rmse(ex['exaa'] - ex['y']):.1f}")
    a = pd.DataFrame(arma)
    print(f"\nARMA(1,1): phi median {a['phi'].median():.2f} [{a['phi'].min():.2f}, {a['phi'].max():.2f}], "
          f"theta median {a['theta'].median():.2f} [{a['theta'].min():.2f}, {a['theta'].max():.2f}]")
    print("\nTraining + prediction time per fit (one cut-off, one test day) [s]:")
    for m, s in seconds.items():
        print(f"  {m:10s} mean {np.mean(s):6.1f}   max {np.max(s):6.1f}   total {np.sum(s) / 60:5.1f} min")


if __name__ == "__main__":
    main()
