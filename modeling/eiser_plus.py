"""Operational linear model (account 2): extended Eiser LEAR + recency, level, hub wind^3.

Eiser LEAR core (one Lasso per MTU, asinh-VST, C=5 clusters, price vectors
D-k / D-k-1 / D-7, 10 m wind and radiation per cluster, load, calendar) with

* the extended-Eiser groups: TTF / EUA / gas cost, control reserve prices,
  EXAA (D-1 12:00), merit-order interactions (``modeling.linear`` "merit"),
* **recency weights**: observation weight 0.5^(age / 21 days), 90-day window
  (operational; the weights keep the last weeks dominant),
* **price level**: mean / min / max of D-k, 7-day moving average and std of
  the same MTU,
* **hub-height wind^3** as additional variables: min(v_hub, 13 m/s)^3 per
  cluster (ICON-D2 120 m for D-1, ECMWF 100 m otherwise).  Missing hub values
  are estimated from the 10 m wind of the cluster (linear fit on the training
  rows that have both) - so a stale hub field never drops the model.

No ARMA error term (the backtests showed no gain).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from modeling.linear_plus import LEVEL, V_RATED_HUB
from modeling.models import _MtuLasso
from modeling.sarimax_en import SarimaxEN

GROUPS = ("fuel", "balancing", "exaa", "merit")


class EiserPlus(SarimaxEN):
    name = "eiser_plus"
    mtu_model = _MtuLasso

    def __init__(self, half_life: float = 21.0):
        super().__init__(groups=GROUPS, half_life=half_life, arma=False)

    def _hub_fit(self, rows: pd.DataFrame) -> None:
        self.hub_coef = {}
        for col in (c for c in rows.columns if c.startswith("hub_cluster_")):
            ws = rows[col.replace("hub_", "ws_")]
            ok = rows[col].notna() & ws.notna()
            if ok.sum() > 500:
                b, a = np.polyfit(ws[ok], rows.loc[ok, col], 1)
            else:
                a, b = 0.0, 1.35
            self.hub_coef[col] = (float(a), float(b))

    def _augment(self, rows: pd.DataFrame) -> pd.DataFrame:
        rows = rows.copy()
        for col, (a, b) in self.hub_coef.items():
            hub = rows[col].fillna(a + b * rows[col.replace("hub_", "ws_")]).clip(lower=0)
            rows[col.replace("hub_", "hub3_")] = hub.clip(upper=V_RATED_HUB) ** 3
        return rows

    def _columns(self, rows: pd.DataFrame) -> pd.DataFrame:
        out = super()._columns(rows)
        extra = [c for c in rows.columns if c.startswith("hub3_")] + [c for c in LEVEL if c in rows.columns]
        return pd.concat([out, rows[extra]], axis=1)

    def fit(self, rows, days):
        self._hub_fit(rows)
        return super().fit(self._augment(rows), days)

    def predict(self, rows, days) -> pd.Series:
        return super().predict(self._augment(rows), days).reindex(rows.index)
