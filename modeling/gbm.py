"""LightGBM variants for the rolling comparison (``lightgbm_backtest.py``).

All variants: one pooled model over all quarter hours (MTU as a feature),
L2 objective, fixed hyperparameters (no tuning on the test period), inputs
built as of the cut-off by ``modeling.features``.  Hub-height wind and cubed
wind are deliberately left out.

``direct``      weather per cluster (10 m wind, direct / diffuse radiation) and
                area means, load, price lags (D-k, D-k-1, D-7, 7-day rolling
                mean / std, daily stats of D-k), TTF / EUA / gas cost, calendar.
``two_stage``   stage 1: weather -> wind onshore / offshore / PV [MW] (trained on
                ENTSO-E actuals, out-of-fold for the price model); stage 2:
                price from predicted renewables, residual load and the
                ``direct`` inputs without the raw cluster weather.
``two_stage_fe`` ``two_stage`` + engineered features that encode how the
                merit order sets the price:
                  - residual load relative to its own day (deviation from the
                    daily mean, rank within the day, daily min / max) -> shape
                  - residual-load ramp over 1 h and residual share of load
                  - thermal cost proxy gas cost x positive residual load
                  - price shape of D-k and D-7 (deviation from the daily mean)
                  - control reserve capacity prices of the cut-off day
                  - EXAA 10:15 price (D-1 12:00 only): level, intraday shape,
                    difference to the D-k price
"""

from __future__ import annotations

import numpy as np
import pandas as pd

GEN = ("gen_wind_onshore", "gen_wind_offshore", "gen_solar")
CALENDAR = ("weekday_", "is_weekend", "is_holiday", "holiday_share")
PRICE = ("p_last", "p_last2", "p_week", "p_roll7_mean", "p_roll7_std",
         "p_last_mean", "p_last_min", "p_last_max", "p_last_std")
FUEL = ("ttf", "eua", "gas_cost", "ttf_chg7")
WEATHER_CLUSTER = ("ws_cluster_", "dir_cluster_", "dif_cluster_")
EXAA = ("p_exaa",)        # NaN except at D-1 12:00 (modeling.features)
WEATHER_MEANS = ("ws_mean", "rad_mean", "ec_ws_mean", "ec_rad_mean", "day_ws_mean", "day_rad_mean", "run_age_h")

PARAMS_STAGE1 = dict(objective="regression", learning_rate=0.05, n_estimators=300, num_leaves=15,
                     min_child_samples=100, colsample_bytree=0.7, subsample=0.8, subsample_freq=1,
                     reg_lambda=1.0, verbose=-1, random_state=0, n_jobs=8)
PARAMS_PRICE = dict(objective="regression", learning_rate=0.03, n_estimators=600, num_leaves=15,
                    min_child_samples=50, colsample_bytree=0.8, subsample=0.8, subsample_freq=1,
                    reg_lambda=1.0, verbose=-1, random_state=0, n_jobs=8)


def _select(rows: pd.DataFrame, prefixes) -> list[str]:
    return [c for c in rows.columns if c.startswith(tuple(prefixes))]


def base_columns(rows: pd.DataFrame, with_cluster_weather: bool) -> list[str]:
    cols = ["mtu", "hour", "load", "load_daily_mean"]
    cols += [c for c in PRICE + FUEL + WEATHER_MEANS + EXAA if c in rows.columns]
    cols += _select(rows, CALENDAR)
    if with_cluster_weather:
        cols += _select(rows, WEATHER_CLUSTER)
    return cols


def engineered(rows: pd.DataFrame, stage1: pd.DataFrame) -> pd.DataFrame:
    res = stage1["residual_load"]
    day = rows["day"]
    grouped = res.groupby(day)
    out = pd.DataFrame(index=rows.index)
    out["res_dev_day"] = res - grouped.transform("mean")
    out["res_rank_day"] = grouped.rank(pct=True)
    out["res_day_max"] = grouped.transform("max")
    out["res_day_min"] = grouped.transform("min")
    out["res_ramp_1h"] = res - res.groupby(day).shift(4).fillna(res)
    out["res_share"] = res / rows["load"].where(rows["load"] > 0)
    out["thermal_cost"] = rows["gas_cost"] * res.clip(lower=0) / 1e4
    out["p_last_shape"] = rows["p_last"] - rows["p_last_mean"]
    out["p_week_shape"] = rows["p_week"] - rows["p_week"].groupby(day).transform("mean")
    if "p_exaa" in rows.columns:            # EXAA shape and level shift vs. D-k
        exaa = rows["p_exaa"]
        out["p_exaa_shape"] = exaa - exaa.groupby(day).transform("mean")
        out["p_exaa_vs_last"] = exaa - rows["p_last"]
    for c in _select(rows, ("bal_",)):
        out[c] = rows[c]
    return out


class GBM:
    def __init__(self, variant: str = "two_stage"):
        assert variant in ("direct", "two_stage", "two_stage_fe")
        self.variant = variant
        self.name = f"lgb_{variant}"

    # ---- stage 1: weather -> renewables -----------------------------------
    def _weather_cols(self, rows):
        return _select(rows, WEATHER_CLUSTER) + [c for c in WEATHER_MEANS if c in rows.columns] + ["mtu", "hour"]

    def _stage1(self, rows, oof: bool) -> pd.DataFrame:
        import lightgbm as lgb

        out = pd.DataFrame(index=rows.index)
        for target in GEN:
            if oof:
                pred = np.full(len(rows), np.nan)
                days = np.sort(rows["day"].unique())
                for fold in np.array_split(days, 5):
                    hold = rows["day"].isin(fold).to_numpy()
                    fit = rows[~hold & rows[target].notna().to_numpy()]
                    model = lgb.LGBMRegressor(**PARAMS_STAGE1).fit(fit[self.wcols], fit[target])
                    pred[hold] = model.predict(rows.loc[hold, self.wcols])
            else:
                pred = self.stage1[target].predict(rows[self.wcols])
            out[f"fc_{target[4:]}"] = np.clip(pred, 0, None)
        out["fc_res"] = out.sum(axis=1)
        out["residual_load"] = rows["load"].to_numpy() - out["fc_res"].to_numpy()
        return out

    def _design(self, rows, stage1=None) -> pd.DataFrame:
        if self.variant == "direct":
            return rows[base_columns(rows, with_cluster_weather=True)]
        parts = [rows[base_columns(rows, with_cluster_weather=False)], stage1]
        if self.variant == "two_stage_fe":
            parts.append(engineered(rows, stage1))
        return pd.concat(parts, axis=1)

    def fit(self, rows, days=None):
        import lightgbm as lgb

        stage1 = None
        if self.variant != "direct":
            self.wcols = self._weather_cols(rows)
            self.stage1 = {}
            for target in GEN:
                fit = rows[rows[target].notna()]
                self.stage1[target] = lgb.LGBMRegressor(**PARAMS_STAGE1).fit(fit[self.wcols], fit[target])
        rows = rows[rows["y"].notna()]
        if self.variant != "direct":
            stage1 = self._stage1(rows, oof=True)
        X = self._design(rows, stage1)
        self.columns = list(X.columns)
        self.model = lgb.LGBMRegressor(**PARAMS_PRICE).fit(X, rows["y"])
        return self

    def predict(self, rows, days=None) -> pd.Series:
        stage1 = None if self.variant == "direct" else self._stage1(rows, oof=False)
        X = self._design(rows, stage1)[self.columns]
        return pd.Series(self.model.predict(X), index=rows.index)

    def importance(self, top: int = 8) -> pd.Series:
        gain = self.model.booster_.feature_importance("gain")
        return pd.Series(gain / gain.sum(), index=self.columns).sort_values(ascending=False).head(top)
