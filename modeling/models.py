"""Point-forecast models with a common ``fit(rows, days) / predict(rows, days)`` interface.

LEAR (after Eiser et al. / Lago et al.): one Lasso per local MTU (96 models).
Inputs per MTU model: the full 96-MTU price vectors of D-k, D-k-1, D-7 and the
row features of that quarter hour.  Price inputs and the target are robustly
standardised (median / MAD) and arcsinh-transformed (VST); the inverse uses
Eiser's empirical bias correction.  Regularisation by 5-fold LassoCV.
Inputs are clipped to their training range (no linear extrapolation).

LightGBM: one pooled model over all quarter hours (long format, MTU as a
feature), L2 objective (we compare RMSE).  The number of trees is chosen by
early stopping on the last 20 % of the training days, then refitted on all
training days.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

Z_075 = 0.6744897501960817
EXCLUDE = {"y", "day"}
# Both models predict the deviation from the mean price of the newest known
# day (D-k): carries the current price level into periods (e.g. autumn) whose
# level the training window has not seen.
ANCHOR = "p_last_mean"


def _robust(values: np.ndarray) -> tuple[float, float]:
    center = np.nanmedian(values)
    scale = np.nanmedian(np.abs(values - center)) / Z_075
    return float(center), float(scale) if np.isfinite(scale) and scale > 1e-9 else 1.0


def row_columns(rows: pd.DataFrame) -> list[str]:
    return [c for c in rows.columns if c not in EXCLUDE]


# --------------------------------------------------------------------------
# LEAR
# --------------------------------------------------------------------------
class _MtuLasso:
    def fit(self, X: pd.DataFrame, y: np.ndarray):
        from sklearn.linear_model import LassoCV

        self.columns = X.columns
        self.fill = X.median()
        X = X.fillna(self.fill).fillna(0.0)
        self.price_cols = [c for c in X.columns if c.startswith("p_")]
        self.params = {}
        Z = pd.DataFrame(index=X.index)
        for c in X.columns:
            values = X[c].to_numpy(dtype=float)
            if c in self.price_cols:
                center, scale = _robust(values)
                Z[c] = np.arcsinh((values - center) / scale)
            else:
                center, scale = values.mean(), values.std()
                scale = scale if scale > 1e-9 else 1.0
                Z[c] = (values - center) / scale
            self.params[c] = (center, scale)
        # inputs outside the training range are clipped: no linear extrapolation
        self.lo, self.hi = Z.min().to_numpy(), Z.max().to_numpy()
        self.y_center, self.y_scale = _robust(y)
        target = np.arcsinh((y - self.y_center) / self.y_scale)
        self.model = LassoCV(cv=5, n_alphas=40, tol=1e-3, max_iter=10_000, n_jobs=1).fit(Z.to_numpy(), target)
        self.residuals = target - self.model.predict(Z.to_numpy())
        self.z_range = (target.min() - 0.5, target.max() + 0.5)
        return self

    def _transform(self, X: pd.DataFrame) -> np.ndarray:
        X = X[self.columns].fillna(self.fill).fillna(0.0)
        Z = np.empty(X.shape)
        for j, c in enumerate(self.columns):
            center, scale = self.params[c]
            values = (X[c].to_numpy(dtype=float) - center) / scale
            Z[:, j] = np.arcsinh(values) if c in self.price_cols else values
        return np.clip(Z, self.lo, self.hi)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        z = np.clip(self.model.predict(self._transform(X)), *self.z_range)
        # E[sinh(z + eps)] with the empirical training residuals (bias correction)
        return self.y_center + self.y_scale * np.sinh(z[:, None] + self.residuals[None, :]).mean(axis=1)


class Lear:
    name = "lear"

    def _matrix(self, rows: pd.DataFrame, days: pd.DataFrame, mtu: int) -> pd.DataFrame:
        part = rows[rows["mtu"] == mtu]
        vectors = days[[c for c in days.columns if "_vec_" in c]]
        X = part[[c for c in row_columns(part) if c not in ("mtu", "hour")]]
        day_vectors = vectors.loc[part["day"]].set_axis(part.index)
        return pd.concat([X, day_vectors], axis=1)

    def fit(self, rows, days):
        def one(m):
            part = rows[rows["mtu"] == m]
            ok = part["y"].notna().to_numpy()
            X = self._matrix(rows, days, m)[ok]
            target = (part["y"] - part[ANCHOR]).to_numpy()[ok]
            return m, _MtuLasso().fit(X, target)

        self.models = dict(Parallel(n_jobs=-1)(delayed(one)(m) for m in sorted(rows["mtu"].unique())))
        return self

    def predict(self, rows, days) -> pd.Series:
        out = pd.Series(np.nan, index=rows.index)
        for m, model in self.models.items():
            mask = rows["mtu"] == m
            if mask.any():
                part = rows[mask]
                out[mask.to_numpy()] = model.predict(self._matrix(rows, days, m)) + part[ANCHOR].to_numpy()
        return out


# --------------------------------------------------------------------------
# LightGBM
# --------------------------------------------------------------------------
class LightGBM:
    name = "lightgbm"
    params = dict(objective="regression", learning_rate=0.03, num_leaves=31, min_child_samples=40,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                  n_estimators=3000, verbose=-1, random_state=0)

    def fit(self, rows, days):
        import lightgbm as lgb

        rows = rows[rows["y"].notna()]
        self.columns = row_columns(rows)
        train_days = np.sort(rows["day"].unique())
        split = train_days[int(len(train_days) * 0.8)]
        inner, valid = rows[rows["day"] < split], rows[rows["day"] >= split]
        probe = lgb.LGBMRegressor(**self.params).fit(
            inner[self.columns], inner["y"] - inner[ANCHOR],
            eval_set=[(valid[self.columns], valid["y"] - valid[ANCHOR])],
            callbacks=[lgb.early_stopping(200, verbose=False)])
        self.n_trees = max(50, int(probe.best_iteration_ * 1.1))
        self.model = lgb.LGBMRegressor(**{**self.params, "n_estimators": self.n_trees}).fit(
            rows[self.columns], rows["y"] - rows[ANCHOR])
        return self

    def predict(self, rows, days) -> pd.Series:
        return pd.Series(self.model.predict(rows[self.columns]) + rows[ANCHOR].to_numpy(), index=rows.index)

    def importance(self, top: int = 15) -> pd.Series:
        gain = self.model.booster_.feature_importance("gain")
        return pd.Series(gain / gain.sum(), index=self.columns).sort_values(ascending=False).head(top)
