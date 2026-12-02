#!/usr/bin/env python3
"""Rolling backtest of the Eiser-style LEAR and its extensions (ablation study).

Every variant is the same model (one Lasso per MTU, arcsinh-VST, C=5
clusters, rolling window) with exactly one change against the baseline, plus
one variant with all changes - so each extension is tested on its own.

    eiser            Eiser baseline: price vectors D-k / D-k-1 / D-7, 10 m wind and
                     radiation per cluster from ONE fixed ICON-D2 run (00Z of D-1;
                     ECMWF for D-2/D-3), load, calendar
    +weather3h       newest ICON-D2 run at the cut-off (03Z / 06Z) instead of 00Z
    +fuel            TTF, EUA, gas cost
    +hub             hub-height wind per cluster (ECMWF 100 m)
    +cube            10 m wind -> min(v, 9)^3
    +hub+cube        hub-height wind, cubed: min(v, 13)^3
    +balancing       control reserve capacity prices of the cut-off day
    +interactions    load x gas, load x wind, wind x gas, load x radiation
    all              newest ICON run + all groups (+ EXAA at D-1 12:00)

As-of rules (``modeling.features``): newest weather run published before the
cut-off (minus 15 min), ICON only for D-1 (D-2/D-3: ECMWF), load forecast only
at D-1 11:00/12:00, EXAA only at D-1 12:00, balancing results of the cut-off
day, prices up to D-k, fuel up to the day before the cut-off day.

    python linear_ablation.py --test-start 2026-11-20 --test-end 2026-12-03 --window 50

Outputs (git-ignored) data/backtest/linear_ablation_{predictions.parquet,
metrics.csv,availability.csv}.  Nothing is submitted.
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
from modeling.linear import GROUPS, LinearEiser

OUT = DATA_ROOT / "backtest"
VARIANTS = {                      # name: (weather mode, groups)
    "eiser": ("fixed00", ()),
    "+weather3h": ("newest", ()),
    "+fuel": ("fixed00", ("fuel",)),
    "+hub": ("fixed00", ("hub",)),
    "+cube": ("fixed00", ("cube",)),
    "+hub+cube": ("fixed00", ("hub", "cube")),
    "+balancing": ("fixed00", ("balancing",)),
    "+interactions": ("fixed00", ("interactions",)),
    "all": ("newest", GROUPS),
}


def rmse(e) -> float:
    return float(np.sqrt(np.nanmean(np.square(e))))


def main() -> None:
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test-start", default="2026-11-20")
    parser.add_argument("--test-end", default="2026-12-03")
    parser.add_argument("--window", type=int, default=50)
    parser.add_argument("--clusters", type=int, default=5)
    parser.add_argument("--cutoffs", default=",".join(c.name for c in CUTOFFS))
    parser.add_argument("--variants", default=",".join(VARIANTS))
    args = parser.parse_args()
    variants = args.variants.split(",")
    OUT.mkdir(parents=True, exist_ok=True)

    test_days = pd.date_range(args.test_start, args.test_end, freq="D")
    first = test_days[0] - pd.Timedelta(days=3 + args.window)
    wanted = set(args.cutoffs.split(","))
    predictions, availability = [], []

    for cutoff in (c for c in CUTOFFS if c.name in wanted):
        began = time.time()
        k = cutoff.days_ahead
        modes = {VARIANTS[v][0] for v in variants} if cutoff.uses_icon else {"newest"}
        sets = {}
        for mode in modes:     # D-2/D-3: ECMWF in both modes -> one feature set
            sets[mode] = features.build(cutoff, args.clusters, first, test_days[-1], weather=mode)
            features.check_no_lookahead(sets[mode], cutoff)
        for day in test_days:
            last_known = day - pd.Timedelta(days=k)
            window_start = last_known - pd.Timedelta(days=args.window - 1)
            ref = sets["newest" if "newest" in sets else next(iter(sets))]
            test_ref = ref.rows[ref.rows["day"] == day]
            pred = pd.DataFrame({"cutoff": cutoff.name, "day": day, "y": test_ref["y"],
                                 "naive_last": test_ref["p_last"], "exaa": test_ref["p_exaa"]})
            for name in variants:
                mode, groups = VARIANTS[name]
                fs = sets[mode if mode in sets else "newest"]
                rows = fs.rows
                train = rows[(rows["day"] >= window_start) & (rows["day"] <= last_known)]
                test = rows[rows["day"] == day]
                pred[name] = LinearEiser(groups).fit(train, fs.days).predict(test, fs.days).reindex(test.index)
            predictions.append(pred)
            for mode, fs in sets.items():
                meta = fs.meta.loc[day]
                availability.append({
                    "cutoff": cutoff.name, "weather_mode": mode, "day": day.date(),
                    "cutoff_time": meta["cutoff"], "train_days": f"{window_start.date()} .. {last_known.date()}",
                    "icon_run": meta["icon_issue"], "ecmwf_run": meta["ecmwf_issue"],
                    "hub_wind": meta["hub_source"], "load": meta["load_source"],
                    "newest_price_day": meta["price_last_day"].date(), "fuel_close": meta["fuel_date"].date(),
                    "balancing_day": meta["balancing_day"].date(), "exaa": bool(meta["exaa_used"]),
                })
        part = pd.concat([p for p in predictions if p["cutoff"].iloc[0] == cutoff.name])
        scores = "  ".join(f"{m} {rmse(part[m] - part['y']):5.1f}" for m in ["naive_last", *variants])
        print(f"{cutoff.name}  {scores}   ({time.time() - began:4.0f} s)", flush=True)

    result = pd.concat(predictions)
    result.to_parquet(OUT / "linear_ablation_predictions.parquet")
    pd.DataFrame(availability).to_csv(OUT / "linear_ablation_availability.csv", index=False)
    models = ["naive_last", *variants]
    table = pd.DataFrame({m: result.groupby("cutoff", sort=False)[["y", m]].apply(
        lambda d, m=m: rmse(d[m] - d["y"])) for m in models})
    table.loc["mean"] = table.mean()
    table.to_csv(OUT / "linear_ablation_metrics.csv")
    print(f"\nTest RMSE [EUR/MWh], {test_days[0].date()} .. {test_days[-1].date()}, "
          f"window {args.window} days, C={args.clusters}")
    print(table.round(1).to_string())
    base = table["eiser"]
    print("\nChange vs. eiser [%] (negative = better)")
    print((100 * (table[variants].sub(base, axis=0)).div(base, axis=0)).round(1).to_string())

    # day-level: in how many test day x cut-off cases does a variant beat eiser?
    daily = result.groupby(["cutoff", "day"]).apply(
        lambda d: pd.Series({m: rmse(d[m] - d["y"]) for m in variants}))
    print("\nShare of (cut-off, day) cases better than eiser")
    print(daily[variants].lt(daily["eiser"], axis=0).mean().round(2).to_string())

    exaa = result[result["exaa"].notna()]
    if len(exaa):
        print(f"\nEXAA 10:15 price as forecast (D-1 12:00, {exaa['day'].nunique()} days with EXAA):")
        for m in ["exaa", "eiser", "all"]:
            print(f"  {m:6s} RMSE {rmse(exaa[m] - exaa['y']):6.1f}")


if __name__ == "__main__":
    main()
