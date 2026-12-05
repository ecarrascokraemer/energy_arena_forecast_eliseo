"""SARIMAX-type model: elastic-net regression on exogenous inputs + ARMA(1,1) errors.

    asinh-price(D, MTU)  =  x(D, MTU)' beta_MTU  +  u(D, MTU)
    u(d)                 =  phi u(d-1) + eps(d) + theta eps(d-1)

* **Exogenous / seasonal-AR part** (focus, as Eiser): the same inputs as the
  revised Eiser model (``LinearEiser`` with fuel, balancing, EXAA,
  interactions), i.e. full price vectors of D-k, D-k-1 and D-7 (the seasonal
  AR terms at lag k, k+1 and 7 days), weather per cluster, load, calendar,
  TTF / EUA / gas cost, control reserve prices, EXAA (D-1 12:00 only).
  One ``ElasticNetCV`` per MTU (l1_ratio chosen by CV, 5 folds), observations
  weighted exponentially by age (half-life ``half_life`` days, newest day = 1).
* **ARMA(1,1) on the daily residual series** of each MTU (in the asinh space).
  phi and theta are shared by all 96 MTUs (pooled conditional least squares,
  same age weights) - 96 separate ARMA fits on ~56 points would be noise.
  Forecast for D with last observed day T = D-k (h = k days ahead):
      u_hat(D) = phi^(h-1) * (phi * u(T) + theta * eps(T))
  i.e. the MA term corrects with the latest innovation, the AR term lets the
  correction decay with the horizon.  Only residuals of days <= D-k are used.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from modeling.linear import LinearEiser
from modeling.models import _MtuLasso

L1_RATIOS = (0.2, 0.5, 0.8, 1.0)


class _MtuElasticNet(_MtuLasso):
    def _estimator(self):
        from sklearn.linear_model import ElasticNetCV

        return ElasticNetCV(l1_ratio=list(L1_RATIOS), cv=5, n_alphas=30, tol=1e-3, max_iter=10_000, n_jobs=1)


def _innovations(u: np.ndarray, phi: float, theta: float) -> np.ndarray:
    """u: days x series (NaN-free); returns eps with eps[0] = u[0] - 0."""
    eps = np.zeros_like(u)
    eps[0] = u[0]
    for t in range(1, len(u)):
        eps[t] = u[t] - phi * u[t - 1] - theta * eps[t - 1]
    return eps


def fit_arma11(u: np.ndarray, weight: np.ndarray) -> tuple[float, float]:
    """Pooled conditional least squares over a (phi, theta) grid."""
    best, arg = np.inf, (0.0, 0.0)
    for phi in np.arange(-0.5, 0.96, 0.05):
        for theta in np.arange(-0.9, 0.91, 0.05):
            if abs(phi + theta) > 1.5:
                continue
            eps = _innovations(u, phi, theta)
            sse = float((weight[1:, None] * eps[1:] ** 2).sum())
            if sse < best:
                best, arg = sse, (float(phi), float(theta))
    return arg


class SarimaxEN(LinearEiser):
    name = "sarimax_en"
    mtu_model = _MtuElasticNet

    def __init__(self, groups=("fuel", "balancing", "exaa", "interactions"), half_life: float = 21.0,
                 arma: bool = True):
        super().__init__(groups)
        self.half_life = half_life
        self.arma = arma

    def _weights(self, rows) -> np.ndarray:
        last = rows.loc[rows["y"].notna(), "day"].max()
        return 0.5 ** ((last - rows["day"]).dt.days.to_numpy() / self.half_life)

    def _arma_days(self, resid: pd.DataFrame) -> pd.DataFrame:
        return resid

    def fit(self, rows, days):
        self._prepare(rows)
        rows = rows.assign(_w=self._weights(rows))

        def one(m):
            part = rows[rows["mtu"] == m]
            ok = part["y"].notna().to_numpy()
            X = self._matrix(rows, days, m)[ok]
            model = self.mtu_model().fit(X, part["y"].to_numpy()[ok], weight=part["_w"].to_numpy()[ok])
            resid = pd.Series(model.residuals, index=part["day"].to_numpy()[ok])
            return m, model, resid.groupby(level=0).mean()      # DST day: an MTU can occur twice

        out = Parallel(n_jobs=-1)(delayed(one)(m) for m in sorted(rows["mtu"].unique()))
        self.models = {m: model for m, model, _ in out}
        resid = self._arma_days(pd.DataFrame({m: r for m, _, r in out}).sort_index())
        full = pd.date_range(resid.index.min(), resid.index.max(), freq="D")
        resid = resid.reindex(full).interpolate(limit_direction="both").fillna(0.0)
        self.last_day = resid.index[-1]
        self.phi, self.theta = 0.0, 0.0
        if self.arma:
            w = 0.5 ** ((self.last_day - resid.index).days.to_numpy() / self.half_life)
            self.phi, self.theta = fit_arma11(resid.to_numpy(), w)
        eps = _innovations(resid.to_numpy(), self.phi, self.theta)
        self.u_last = pd.Series(resid.to_numpy()[-1], index=resid.columns)
        self.eps_last = pd.Series(eps[-1], index=resid.columns)
        return self

    def predict(self, rows, days) -> pd.Series:
        out = pd.Series(np.nan, index=rows.index)
        for m, model in self.models.items():
            mask = (rows["mtu"] == m).to_numpy()
            if not mask.any():
                continue
            part = rows[mask]
            h = (part["day"] - self.last_day).dt.days.to_numpy()
            shift = np.zeros(len(part))
            if self.arma:
                shift = self.phi ** np.maximum(h - 1, 0) * (self.phi * self.u_last[m] + self.theta * self.eps_last[m])
            X = self._matrix(rows, days, m)
            z = np.clip(model.model.predict(model._transform(X)) + shift, *model.z_range)
            out[mask] = model.y_center + model.y_scale * np.sinh(z[:, None] + model.residuals[None, :]).mean(axis=1)
        return out
