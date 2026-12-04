"""Most elaborate linear candidate: SARIMAX-type elastic net with hub-height
wind power proxy, price level, ramps, MA terms and last autumn / winter.

Built on ``SarimaxEN`` (elastic net per MTU, asinh-VST, pooled ARMA(1,1) on the
daily residuals) with the extended-Eiser inputs (fuel, balancing, EXAA,
merit-order interactions, load) plus:

* **wind at hub height, power-curve scaled**: ``min(v_hub, 13 m/s)^3`` per
  cluster instead of 10 m wind (ICON-D2 120 m for D-1, ECMWF 100 m for D-2 /
  D-3, ICON ``previous_day1`` 120 m for winter days).  Where a hub value is
  missing (ECMWF 100 m backlog) it is **estimated** from the 10 m wind of the
  same cluster by a linear fit on the training rows that have both.
* **price level**: mean / min / max of D-k, 7-day moving average and std
  of the same MTU (``p_roll7_*``), gas cost (in ``fuel``).
* **moving average**: 7-day price MA as a regressor + the MA(1) term of the
  ARMA(1,1) error model; **autocorrelation**: price vectors D-k, D-k-1, D-7
  (seasonal AR) + AR(1) error term.
* **ramps** (1 h, within the day): load, wind power proxy, radiation, and the
  price shape of D-k / D-7 (``p_last`` - ``p_last`` 1 h earlier).
* **recency + history**: exponential age weights (half-life 21 d) on the
  rolling window; last autumn / winter (2025-10-01 .. 2026-02-28) added with
  a constant weight ``history_weight``.  The ARMA part is fitted on the
  rolling window only (contiguous days).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from modeling.sarimax_en import SarimaxEN

V_RATED_HUB = 13.0
LEVEL = ("p_last_mean", "p_last_min", "p_last_max", "p_roll7_mean", "p_roll7_std")


def _ramp(values: pd.Series, day: pd.Series) -> pd.Series:
    return (values - values.groupby(day).shift(4)).fillna(0.0)


class ComplexLinear(SarimaxEN):
    name = "linear_complex"

    def __init__(self, window_days: int = 56, half_life: float = 21.0, history_weight: float = 0.25):
        super().__init__(groups=("fuel", "balancing", "exaa", "merit", "hub", "cube"), half_life=half_life)
        self.window_days = window_days
        self.history_weight = history_weight

    # ---- inputs -------------------------------------------------------------
    def _hub_fit(self, rows: pd.DataFrame) -> None:
        self.hub_coef = {}
        for col in (c for c in rows.columns if c.startswith("hub_cluster_")):
            ws = rows[col.replace("hub_", "ws_")]
            ok = rows[col].notna() & ws.notna()
            if ok.sum() > 500:
                b, a = np.polyfit(ws[ok], rows.loc[ok, col], 1)
            else:                                     # log-law ratio 10 m -> ~110 m
                a, b = 0.0, 1.35
            self.hub_coef[col] = (float(a), float(b))

    def _augment(self, rows: pd.DataFrame) -> pd.DataFrame:
        rows = rows.sort_index().copy()
        day = rows["day"]
        for col, (a, b) in self.hub_coef.items():
            rows[col] = rows[col].fillna(a + b * rows[col.replace("hub_", "ws_")]).clip(lower=0)
        hub = rows[list(self.hub_coef)]
        rows["wind_power"] = (hub.clip(upper=V_RATED_HUB) ** 3).mean(axis=1)
        rad = rows[[c for c in rows.columns if c.startswith(("dir_cluster_", "dif_cluster_"))]].sum(axis=1)
        rows["ramp_load"] = _ramp(rows["load"], day)
        rows["ramp_wind"] = _ramp(rows["wind_power"], day)
        rows["ramp_rad"] = _ramp(rad, day)
        rows["p_last_ramp"] = _ramp(rows["p_last"], day)
        rows["p_week_ramp"] = _ramp(rows["p_week"], day)
        return rows

    def _columns(self, rows: pd.DataFrame) -> pd.DataFrame:
        out = super()._columns(rows)
        out = out.drop(columns=[c for c in out.columns if c.startswith("ws_cluster_")])
        extra = [*LEVEL, "ramp_load", "ramp_wind", "ramp_rad", "p_last_ramp", "p_week_ramp"]
        return pd.concat([out, rows[[c for c in extra if c in rows.columns]]], axis=1)

    # ---- weights / ARMA days ------------------------------------------------
    def _weights(self, rows) -> np.ndarray:
        last = rows.loc[rows["y"].notna(), "day"].max()
        age = (last - rows["day"]).dt.days.to_numpy()
        recent = age < self.window_days
        return np.where(recent, 0.5 ** (age / self.half_life), self.history_weight)

    def _arma_days(self, resid: pd.DataFrame) -> pd.DataFrame:
        last = resid.index.max()
        return resid[resid.index > last - pd.Timedelta(days=self.window_days)]

    # ---- fit / predict ------------------------------------------------------
    def fit(self, rows, days):
        self._hub_fit(rows)
        return super().fit(self._augment(rows), days)

    def predict(self, rows, days) -> pd.Series:
        return super().predict(self._augment(rows), days).reindex(rows.index)
