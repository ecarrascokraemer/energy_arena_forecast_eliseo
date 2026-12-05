#!/usr/bin/env python3
"""Rolling backtest of Google TimesFM 2.5 (200M, zero-shot) for all 8 cut-offs.

TimesFM is a pretrained foundation model: there is **no training**, only
inference on a context window.  Two variants:

    tsfm          univariate: the last ``CONTEXT_DAYS`` days of 15-min DE-LU prices
                  up to the end of D-k -> forecast D-k+1 .. D, keep day D
    tsfm_xreg     TimesFM + in-context linear regression on covariates
                  (``forecast_with_covariates``, mode "xreg + timesfm"): load,
                  wind and radiation area means, gas cost, and at D-1 12:00 the
                  EXAA 10:15 price.  Covariates of every context / horizon day are
                  taken from the as-of feature rows (``modeling.features``) of that
                  day, i.e. the forecast that existed - nothing after the cut-off.

Runs in three steps because TimesFM lives in its own venv (``.venv-tsfm``):

    .venv/bin/python      timesfm_backtest.py export   --test-start 2026-11-23 --test-end 2026-11-29
    .venv-tsfm/bin/python timesfm_backtest.py forecast
    .venv/bin/python      timesfm_backtest.py evaluate

Nothing is submitted.
"""

from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "backtest"
CASES = OUT / "timesfm_cases.parquet"
PRED = OUT / "timesfm_predictions.parquet"
CONTEXT_DAYS = 30
COVARIATES = ("load", "ws_mean", "rad_mean", "gas_cost")


def rmse(e) -> float:
    return float(np.sqrt(np.nanmean(np.square(e))))


# ---------------------------------------------------------------------------
def export(args) -> None:
    from modeling import features
    from modeling.cutoffs import CUTOFFS

    warnings.filterwarnings("ignore")
    test_days = pd.date_range(args.test_start, args.test_end, freq="D")
    first = test_days[0] - pd.Timedelta(days=CONTEXT_DAYS + 4)
    cases = []
    for cutoff in CUTOFFS:
        k = cutoff.days_ahead
        fs = features.build(cutoff, 5, first, test_days[-1], weather="newest")
        features.check_no_lookahead(fs, cutoff)
        rows = fs.rows.sort_index()
        for day in test_days:
            last_known = day - pd.Timedelta(days=k)
            span = rows[rows["day"].between(last_known - pd.Timedelta(days=CONTEXT_DAYS - 1), day)]
            context = span[span["day"] <= last_known]
            assert span["day"].nunique() == CONTEXT_DAYS + k, f"{cutoff.name} {day.date()}: missing days"
            assert context["y"].notna().all()
            cov = {c: span[c].ffill().bfill().to_numpy(float).tolist() for c in COVARIATES}
            if cutoff.name == "D-1_1200":     # EXAA of D known at 12:00; context days: past auctions
                exaa = features._exaa_matrix()
                vec = []
                for d, block in span.groupby("day", sort=True):
                    m = block["mtu"].to_numpy()
                    vec += exaa.loc[d].to_numpy()[m].tolist() if d in exaa.index else [np.nan] * len(m)
                assert np.isfinite(vec).all(), f"EXAA missing {day.date()}"
                cov["p_exaa"] = vec
            cases.append({
                "cutoff": cutoff.name, "day": day, "context": context["y"].to_numpy(float).tolist(),
                "horizon": int(len(span) - len(context)),
                "day_stamps": span.index[span["day"] == day].astype("int64").tolist(),
                "covariates": {c: v for c, v in cov.items()},
            })
        print(f"{cutoff.name}: {len(test_days)} cases", flush=True)
    frame = pd.DataFrame(cases)
    frame["covariates"] = frame["covariates"].map(lambda d: {c: d.get(c) for c in (*COVARIATES, "p_exaa")})
    frame.to_parquet(CASES)
    print(f"-> {CASES}")


# ---------------------------------------------------------------------------
def forecast(args) -> None:
    import timesfm
    import torch

    torch.set_float32_matmul_precision("high")
    cases = pd.read_parquet(CASES)
    began = time.time()
    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
    model.compile(timesfm.ForecastConfig(
        max_context=CONTEXT_DAYS * 100, max_horizon=384, normalize_inputs=True,
        use_continuous_quantile_head=True, force_flip_invariance=True,
        infer_is_positive=False, fix_quantile_crossing=True, return_backcast=True))
    load_s = time.time() - began
    print(f"model load + compile {load_s:.0f} s", flush=True)

    out, times = [], {"tsfm": [], "tsfm_xreg": []}
    for _, case in cases.iterrows():
        context = np.asarray(case["context"], dtype=float)
        h, n_day = int(case["horizon"]), len(case["day_stamps"])
        t = time.time()
        point, _ = model.forecast(horizon=h, inputs=[context])
        times["tsfm"].append(time.time() - t)
        uni = point[0][:h][-n_day:]

        t = time.time()
        cov = {c: [np.asarray(v, dtype=float).tolist()] for c, v in case["covariates"].items() if v is not None}
        xreg, _ = model.forecast_with_covariates(
            inputs=[context.tolist()], dynamic_numerical_covariates=cov,
            xreg_mode="xreg + timesfm", normalize_xreg_target_per_input=True, ridge=1.0)
        times["tsfm_xreg"].append(time.time() - t)
        withx = np.asarray(xreg[0])[:h][-n_day:]
        out.append(pd.DataFrame({"cutoff": case["cutoff"], "day": case["day"],
                                 "timestamp": pd.to_datetime(np.asarray(case["day_stamps"]), utc=True),
                                 "tsfm": uni, "tsfm_xreg": withx}))
    pd.concat(out).to_parquet(PRED)
    print(f"-> {PRED}")
    for m, s in times.items():
        print(f"  {m:10s} inference per case: mean {np.mean(s):5.2f} s, max {np.max(s):5.2f} s, "
              f"total {np.sum(s):6.0f} s  (+ one-off load/compile {load_s:.0f} s)")


# ---------------------------------------------------------------------------
def evaluate(args) -> None:
    lgb = pd.read_parquet(OUT / "lgb_long_predictions.parquet").rename_axis("timestamp").reset_index()
    ts = pd.read_parquet(PRED)
    df = lgb.merge(ts, on=["cutoff", "day", "timestamp"], how="inner")
    assert len(df) == len(ts), "timestamps of TimesFM and LightGBM cases do not match"
    models = ["naive_last", "lgb_long", "lgb_90d", "tsfm", "tsfm_xreg"]
    order = list(dict.fromkeys(df["cutoff"]))
    t = pd.DataFrame({m: df.groupby("cutoff")[["y", m]].apply(lambda d, m=m: rmse(d[m] - d["y"]))
                      for m in models}).reindex(order)
    t.loc["mean"] = t.mean()
    print(f"Test RMSE [EUR/MWh], {df['day'].min().date()} .. {df['day'].max().date()}")
    print(t.round(1).to_string())
    daily = df.groupby("day").apply(lambda d: pd.Series({m: rmse(d[m] - d["y"]) for m in models}))
    print("\nRMSE per test day (all cut-offs pooled):")
    print(daily.round(1).to_string())
    last = df[df["cutoff"] == "D-1_1200"]
    print("\nD-1 12:00 incl. EXAA alone: " + "  ".join(
        f"{m} {rmse(last[m] - last['y']):.1f}" for m in ["exaa", *models]))
    t.to_csv(OUT / "timesfm_vs_lgb_metrics.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["export", "forecast", "evaluate"])
    parser.add_argument("--test-start", default="2026-11-23")
    parser.add_argument("--test-end", default="2026-11-29")
    args = parser.parse_args()
    {"export": export, "forecast": forecast, "evaluate": evaluate}[args.step](args)


if __name__ == "__main__":
    main()
