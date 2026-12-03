#!/usr/bin/env python3
"""Rolling backtest of LightGBM variants for all 8 cut-offs (retrained every day).

Variants (``modeling.gbm``; no hub-height wind, no cubed wind):
    lgb_direct            one-stage, cluster weather + lags + load + fuel + calendar
    lgb_two_stage         weather -> renewables -> residual load -> price
    lgb_two_stage_fe      + engineered merit-order / shape features, balancing
    lgb_two_stage_fe_winter  as ``lgb_two_stage_fe``, training window plus
                          autumn / winter 2025/26 (2025-10-01 .. 2026-02-28);
                          ICON for D-1 there is the ``previous_day1`` proxy
                          (no single runs before 2026-04), D-2/D-3 ECMWF as usual

Training days per test day D and cut-off D-k: D-k-window+1 .. D-k (prices
known); actual generation of D-k is masked (incomplete at the cut-off).  All
features as of the cut-off (``modeling.features``): newest weather run,
ICON only for D-1, load forecast only at D-1 11:00/12:00, fuel up to the
day before the cut-off day, balancing of the cut-off day.  EXAA is not used
(too little history).  Nothing is submitted.

    python lightgbm_backtest.py --test-start 2026-11-21 --test-end 2026-12-04 --window 60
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
from modeling.gbm import GEN, GBM

OUT = DATA_ROOT / "backtest"
WINTER = (pd.Timestamp("2025-10-01"), pd.Timestamp("2026-02-28"))
VARIANTS = {
    "lgb_direct": ("direct", False),
    "lgb_two_stage": ("two_stage", False),
    "lgb_two_stage_fe": ("two_stage_fe", False),
    "lgb_two_stage_fe_winter": ("two_stage_fe", True),
}


def rmse(e) -> float:
    return float(np.sqrt(np.nanmean(np.square(e))))


def main() -> None:
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test-start", default="2026-11-21")
    parser.add_argument("--test-end", default="2026-12-04")
    parser.add_argument("--window", type=int, default=60)
    parser.add_argument("--clusters", type=int, default=5)
    parser.add_argument("--cutoffs", default=",".join(c.name for c in CUTOFFS))
    parser.add_argument("--variants", default=",".join(VARIANTS))
    args = parser.parse_args()
    variants = args.variants.split(",")
    use_winter = any(VARIANTS[v][1] for v in variants)
    OUT.mkdir(parents=True, exist_ok=True)

    test_days = pd.date_range(args.test_start, args.test_end, freq="D")
    first = WINTER[0] if use_winter else test_days[0] - pd.Timedelta(days=3 + args.window)
    wanted = set(args.cutoffs.split(","))
    predictions, importances = [], []

    for cutoff in (c for c in CUTOFFS if c.name in wanted):
        began = time.time()
        k = cutoff.days_ahead
        fs = features.build(cutoff, args.clusters, first, test_days[-1], icon_proxy=use_winter)
        features.check_no_lookahead(fs, cutoff)
        rows, proxy = fs.rows, fs.meta["icon_proxy"]
        winter_days = rows["day"].between(*WINTER)
        for day in test_days:
            last_known = day - pd.Timedelta(days=k)
            window = rows["day"].between(last_known - pd.Timedelta(days=args.window - 1), last_known)
            test = rows[rows["day"] == day]
            assert not proxy.loc[day], f"{cutoff.name} {day.date()}: proxy weather in a test day"
            pred = pd.DataFrame({"cutoff": cutoff.name, "day": day, "y": test["y"], "naive_last": test["p_last"]})
            for name in variants:
                variant, winter = VARIANTS[name]
                train = rows[window | (winter_days if winter else False)].copy()
                if not winter:
                    assert not proxy.reindex(train["day"].unique()).any(), "proxy weather in the window"
                train.loc[train["day"] >= last_known, list(GEN)] = np.nan   # D-k generation incomplete
                model = GBM(variant).fit(train)
                pred[name] = model.predict(test).reindex(test.index)
                if day == test_days[-1]:
                    importances.append(model.importance(8).rename(f"{cutoff.name} {name}"))
            predictions.append(pred)
        part = pd.concat([p for p in predictions if p["cutoff"].iloc[0] == cutoff.name])
        scores = "  ".join(f"{m} {rmse(part[m] - part['y']):5.1f}" for m in ["naive_last", *variants])
        print(f"{cutoff.name}  {scores}   ({time.time() - began:4.0f} s)", flush=True)

    result = pd.concat(predictions)
    result.to_parquet(OUT / "lightgbm_variants_predictions.parquet")
    models = ["naive_last", *variants]

    def table(frame):
        t = pd.DataFrame({m: frame.groupby("cutoff", sort=False)[["y", m]].apply(
            lambda d, m=m: rmse(d[m] - d["y"])) for m in models})
        t.loc["mean"] = t.mean()
        return t

    full = table(result)
    full.to_csv(OUT / "lightgbm_variants_metrics.csv")
    print(f"\nTest RMSE [EUR/MWh], {test_days[0].date()} .. {test_days[-1].date()}, window {args.window} days")
    print(full.round(1).to_string())
    spike = result.groupby("day")["y"].max().idxmax()
    if result["day"].nunique() > 1:
        print(f"\nwithout the most extreme day ({spike.date()}):")
        print(table(result[result["day"] != spike]).round(1).to_string())
    daily = result.groupby(["cutoff", "day"]).apply(lambda d: pd.Series({m: rmse(d[m] - d["y"]) for m in variants}))
    print("\nshare of (cut-off, day) cases better than lgb_direct")
    print(daily[variants].lt(daily["lgb_direct"], axis=0).mean().round(2).to_string())
    print("\nfeature importance (gain share, last test day):")
    for imp in importances:
        print(f"  {imp.name}: " + ", ".join(f"{i} {v:.0%}" for i, v in imp.items()))


if __name__ == "__main__":
    main()
