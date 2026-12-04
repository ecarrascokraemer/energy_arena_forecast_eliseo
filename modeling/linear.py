"""Eiser-style LEAR with switchable extra variable groups (ablation study).

Baseline (``groups=()``), as Eiser et al.: one Lasso per local MTU (96
models), arcsinh-VST on prices and target, inputs
  * full 96-MTU price vectors of D-k, D-k-1 and D-7,
  * wind speed (10 m) and direct / diffuse radiation per weather cluster (C=5),
  * load (day-ahead forecast at D-1 11:00/12:00, otherwise actual load of D-7),
  * weekday dummies, national holiday, share of states with a holiday.
Weather for D-1 comes from one fixed daily ICON-D2 run (00Z) unless the
feature set was built with ``weather="newest"`` (3-hourly updates, see
``modeling.features``).

Extra groups (each can be switched on alone or together):
  fuel          TTF, EUA, gas marginal cost TTF/0.55 + 0.37 EUA
  hub           wind speed at hub height per cluster (ICON 120 m / ECMWF 100 m)
  cube          wind speeds -> min(v, v_rated)^3 (power curve below rated
                speed; v_rated 13 m/s at hub height, 9 m/s at 10 m)
  balancing     control reserve capacity prices (FCR, aFRR +/-, mFRR +/-) of
                the same 4-h block on the cut-off day
  exaa          EXAA 10:15 auction price of the same quarter hour (D-1 12:00 only)
  interactions  load x gas cost, load x wind, wind x gas cost, load x radiation
                (scarcity / spike situations: high load, little wind, high fuel)
  merit         merit-order interactions (replaces ``interactions``):
                  load x gas cost   - more demand pushes gas plants to the margin; the
                                      price effect scales with the fuel cost
                  wind x gas cost   - wind displaces thermal plants; the saving per
                  rad x gas cost      MWh (and so the price drop) scales with gas cost
                  load x wind       - wind lowers the price most when load is high
                                      (residual load decides the marginal plant)
                  load x gas x low-wind indicator (wind below its 25 % quantile of the
                                      training window) - scarcity / spike regime
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from modeling.models import Lear

GROUPS = ("fuel", "hub", "cube", "balancing", "exaa", "interactions", "merit")
CALENDAR = ("weekday_", "is_holiday", "holiday_share")
V_RATED = {"ws_": 9.0, "hub_": 13.0}


class LinearEiser(Lear):
    name = "linear_eiser"

    def __init__(self, groups=()):
        super().__init__(anchor=False)
        unknown = set(groups) - set(GROUPS)
        assert not unknown, unknown
        self.groups = tuple(groups)

    def _columns(self, rows: pd.DataFrame) -> pd.DataFrame:
        g = self.groups
        out = {}
        wind_prefixes = ["ws_cluster_"] + (["hub_cluster_"] if "hub" in g else [])
        for prefix in wind_prefixes:
            for c in (c for c in rows.columns if c.startswith(prefix)):
                v = rows[c]
                if "cube" in g:
                    v = v.clip(lower=0, upper=V_RATED[prefix.split("cluster_")[0]]) ** 3
                out[c] = v
        for c in rows.columns:
            if c.startswith(("dir_cluster_", "dif_cluster_")) or c == "load" or c.startswith(CALENDAR):
                out[c] = rows[c]
        if "fuel" in g:
            for c in ("ttf", "eua", "gas_cost"):
                out[c] = rows[c]
        if "balancing" in g:
            for c in (c for c in rows.columns if c.startswith("bal_")):
                out[c] = rows[c]
        if "exaa" in g:
            out["p_exaa"] = rows["p_exaa"]
        if "interactions" in g:
            wind_cols = [c for c in out if c.startswith("hub_cluster_" if "hub" in g else "ws_cluster_")]
            wind = pd.DataFrame({c: out[c] for c in wind_cols}).mean(axis=1)
            rad = rows[[c for c in rows.columns if c.startswith(("dir_cluster_", "dif_cluster_"))]].sum(axis=1)
            load = rows["load"] / 1e3
            out["ix_load_gas"] = load * rows["gas_cost"]
            out["ix_load_wind"] = load * wind
            out["ix_wind_gas"] = wind * rows["gas_cost"]
            out["ix_load_rad"] = load * rad
        if "merit" in g:
            wind_cols = [c for c in out if c.startswith("hub_cluster_" if "hub" in g else "ws_cluster_")]
            wind = pd.DataFrame({c: out[c] for c in wind_cols}).mean(axis=1)
            rad = rows[[c for c in rows.columns if c.startswith(("dir_cluster_", "dif_cluster_"))]].sum(axis=1)
            load, gas = rows["load"] / 1e3, rows["gas_cost"]
            out["mx_load_gas"] = load * gas
            out["mx_wind_gas"] = wind * gas
            out["mx_rad_gas"] = rad * gas
            out["mx_load_wind"] = load * wind
            out["mx_scarcity"] = load * gas * (wind < self.low_wind)
        return pd.DataFrame(out, index=rows.index)

    def _prepare(self, rows: pd.DataFrame) -> None:
        """Training-only statistics used by ``_columns`` (set before the
        parallel per-MTU fits, so workers and predict use the same value)."""
        if "merit" in self.groups:
            self.low_wind = np.inf
            z = self._columns(rows)
            prefix = "hub_cluster_" if "hub" in self.groups else "ws_cluster_"
            self.low_wind = float(z[[c for c in z.columns if c.startswith(prefix)]].mean(axis=1).quantile(0.25))

    def fit(self, rows, days):
        self._prepare(rows)
        return super().fit(rows, days)

    def _matrix(self, rows: pd.DataFrame, days: pd.DataFrame, mtu: int) -> pd.DataFrame:
        part = rows[rows["mtu"] == mtu]
        vectors = days[[c for c in days.columns if "_vec_" in c]]
        day_vectors = vectors.loc[part["day"]].set_axis(part.index)
        return pd.concat([self._columns(part), day_vectors], axis=1)
