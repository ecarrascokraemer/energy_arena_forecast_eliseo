#!/usr/bin/env python3
"""Rolling 30-day backtest of three linear models, all 8 cut-offs, retrained daily.

    eiser          classic Eiser LEAR: Lasso per MTU, asinh-VST, C=5 clusters,
                   price vectors D-k / D-k-1 / D-7, 10 m wind + radiation per
                   cluster from the fixed ICON-D2 00Z run of D-1 (ECMWF for
                   D-2 / D-3), load, calendar; window 56 days
    eiser_ext      extended Eiser: newest 3-hourly weather run, TTF / EUA / gas
                   cost, control reserve prices, EXAA (D-1 12:00), merit-order
                   interactions (``modeling.linear`` group ``merit``); 56 days
    linear_complex ``modeling.linear_plus.ComplexLinear``: elastic net + ARMA(1,1),
                   hub-height wind^3 (estimated where missing), price level,
                   moving averages, ramps, age weights; 56-day window plus
                   autumn / winter 2025/26 (weight 0.25, ICON-D2 previous_day1
                   proxy for D-1 weather there)

Benchmarks: naive (price of D-k), and at D-1 12:00 the EXAA 10:15 price itself.

As-of (``modeling.features`` + ``check_no_lookahead``): newest weather run
published before the cut-off - 15 min, ICON only for D-1, load forecast only at
D-1 11:00 / 12:00, EXAA only at D-1 12:00, prices up to D-k, fuel up to the
day before the cut-off day, balancing of the cut-off day.  Proxy weather only
in winter training days (asserted).  Nothing is submitted.

    python linear_rolling_backtest.py --test-start 2026-11-05 --test-end 2026-12-04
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
from modeling.linear import LinearEiser
from modeling.linear_plus import ComplexLinear

OUT = DATA_ROOT / "backtest"
WINTER = (pd.Timestamp("2025-10-01"), pd.Timestamp("2026-02-28"))
EXT_GROUPS = ("fuel", "balancing", "exaa", "merit")
MODELS = ["eiser", "eiser_ext", "linear_complex"]


def rmse(e) -> float:
    return float(np.sqrt(np.nanmean(np.square(e))))


def main() -> None:
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test-start", default="2026-11-05")
    parser.add_argument("--test-end", default="2026-12-04")
    parser.add_argument("--window", type=int, default=56)
    parser.add_argument("--clusters", type=int, default=5)
    parser.add_argument("--cutoffs", default=",".join(c.name for c in CUTOFFS))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    test_days = pd.date_range(args.test_start, args.test_end, freq="D")
    first = test_days[0] - pd.Timedelta(days=3 + args.window)
    wanted = set(args.cutoffs.split(","))
    predictions, seconds = [], defaultdict(list)

    for cutoff in (c for c in CUTOFFS if c.name in wanted):
        began = time.time()
        k = cutoff.days_ahead
        new = features.build(cutoff, args.clusters, WINTER[0], test_days[-1], weather="newest", icon_proxy=True)
        features.check_no_lookahead(new, cutoff)
        old = new
        if cutoff.uses_icon:
            old = features.build(cutoff, args.clusters, first, test_days[-1], weather="fixed00")
            features.check_no_lookahead(old, cutoff)
        proxy = new.meta["icon_proxy"]
        for day in test_days:
            last_known = day - pd.Timedelta(days=k)
            assert not proxy.loc[day], f"{cutoff.name} {day.date()}: proxy weather in a test day"

            def window(fs):
                r = fs.rows
                inside = r["day"].between(last_known - pd.Timedelta(days=args.window - 1), last_known)
                return r[inside]

            test_new, test_old = new.rows[new.rows["day"] == day], old.rows[old.rows["day"] == day]
            pred = pd.DataFrame({"cutoff": cutoff.name, "day": day, "y": test_new["y"],
                                 "naive_last": test_new["p_last"], "exaa": test_new["p_exaa"]})

            t = time.time()
            train = window(old)
            assert not old.meta["icon_proxy"].reindex(train["day"].unique()).any()
            pred["eiser"] = LinearEiser(()).fit(train, old.days).predict(test_old, old.days).reindex(pred.index)
            seconds["eiser"].append(time.time() - t)

            t = time.time()
            train = window(new)
            assert not proxy.reindex(train["day"].unique()).any()
            pred["eiser_ext"] = LinearEiser(EXT_GROUPS).fit(train, new.days).predict(test_new, new.days)
            seconds["eiser_ext"].append(time.time() - t)

            t = time.time()
            r = new.rows
            hist = r["day"].between(*WINTER) & (r["day"] < last_known - pd.Timedelta(days=args.window - 1))
            train = r[r.index.isin(window(new).index) | hist]
            assert train["day"].max() <= last_known
            model = ComplexLinear(window_days=args.window).fit(train, new.days)
            pred["linear_complex"] = model.predict(test_new, new.days)
            seconds["linear_complex"].append(time.time() - t)
            pred["phi"], pred["theta"] = model.phi, model.theta
            predictions.append(pred)
        part = pd.concat([p for p in predictions if p["cutoff"].iloc[0] == cutoff.name])
        scores = "  ".join(f"{m} {rmse(part[m] - part['y']):5.1f}" for m in ["naive_last", *MODELS])
        print(f"{cutoff.name}  {scores}   ({time.time() - began:4.0f} s)", flush=True)

    result = pd.concat(predictions)
    result.to_parquet(OUT / "linear_rolling_predictions.parquet")
    models = ["naive_last", *MODELS]

    def table(frame, cols=models):
        t = pd.DataFrame({m: frame.groupby("cutoff", sort=False)[["y", m]].apply(
            lambda d, m=m: rmse(d[m] - d["y"])) for m in cols})
        t.loc["mean"] = t.mean()
        return t

    full = table(result)
    full.to_csv(OUT / "linear_rolling_metrics.csv")
    print(f"\nTest RMSE [EUR/MWh], {test_days[0].date()} .. {test_days[-1].date()}, window {args.window} days")
    print(full.round(1).to_string())
    peaks = result.groupby("day")["y"].max().sort_values(ascending=False)
    spike = peaks.index[0]
    print(f"\nwithout the most extreme day ({spike.date()}, max {peaks.iloc[0]:.0f}):")
    print(table(result[result["day"] != spike]).round(1).to_string())
    daily = result.groupby(["cutoff", "day"]).apply(lambda d: pd.Series({m: rmse(d[m] - d["y"]) for m in models}))
    print("\nmedian daily RMSE over all (cut-off, day) cases:")
    print(daily.median().round(1).to_string())
    print("\nshare of (cut-off, day) cases better than classic eiser:")
    print(daily[MODELS[1:]].lt(daily["eiser"], axis=0).mean().round(2).to_string())

    last = result[result["cutoff"] == "D-1_1200"]
    if len(last):
        cols = ["exaa", "naive_last", *MODELS]
        print("\nD-1 12:00 vs. EXAA 10:15 price as forecast:")
        for label, frame in (("all days", last), (f"without {spike.date()}", last[last["day"] != spike])):
            print(f"  {label:20s} " + "  ".join(f"{m} {rmse(frame[m] - frame['y']):6.1f}" for m in cols))
        d12 = daily.xs("D-1_1200", level="cutoff")
        exaa_daily = last.groupby("day").apply(lambda d: rmse(d["exaa"] - d["y"]))
        print("  days on which the model beats EXAA: " + ", ".join(
            f"{m} {(d12[m] < exaa_daily).mean():.0%}" for m in MODELS))
    print(f"\nARMA(1,1) of linear_complex: phi median {result['phi'].median():.2f}, "
          f"theta median {result['theta'].median():.2f}")
    print("\nTraining + prediction time per fit (one cut-off, one test day) [s]:")
    for m, s in seconds.items():
        print(f"  {m:15s} mean {np.mean(s):6.1f}   max {np.max(s):6.1f}   total {np.sum(s) / 60:5.1f} min")


if __name__ == "__main__":
    main()
