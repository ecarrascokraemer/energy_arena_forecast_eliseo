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
EXCLUDE = {"y", "day", "gen_wind_onshore", "gen_wind_offshore", "gen_solar"}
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
    def _estimator(self):
        from sklearn.linear_model import LassoCV

        return LassoCV(cv=5, n_alphas=40, tol=1e-3, max_iter=10_000, n_jobs=1)

    def fit(self, X: pd.DataFrame, y: np.ndarray, weight: np.ndarray | None = None):

        self.columns = X.columns
        self.fill = X.median()
        X = X.fillna(self.fill).fillna(0.0)
        self.price_cols = [c for c in X.columns if c.startswith("p_")]
        self.params = {}
        Z = {}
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
        Z = pd.DataFrame(Z, index=X.index)
        # inputs outside the training range are clipped: no linear extrapolation
        self.lo, self.hi = Z.min().to_numpy(), Z.max().to_numpy()
        self.y_center, self.y_scale = _robust(y)
        target = np.arcsinh((y - self.y_center) / self.y_scale)
        self.model = self._estimator().fit(Z.to_numpy(), target, sample_weight=weight)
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
    """``anchor=False`` is Eiser's setup (target = price); ``anchor=True`` models
    the deviation from the newest known day's mean price."""
    name = "lear"

    def __init__(self, anchor: bool = False):
        self.anchor = anchor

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
            target = (part["y"] - (part[ANCHOR] if self.anchor else 0.0)).to_numpy()[ok]
            return m, _MtuLasso().fit(X, target)

        self.models = dict(Parallel(n_jobs=-1)(delayed(one)(m) for m in sorted(rows["mtu"].unique())))
        return self

    def predict(self, rows, days) -> pd.Series:
        out = pd.Series(np.nan, index=rows.index)
        for m, model in self.models.items():
            mask = rows["mtu"] == m
            if mask.any():
                part = rows[mask]
                level = part[ANCHOR].to_numpy() if self.anchor else 0.0
                out[mask.to_numpy()] = model.predict(self._matrix(rows, days, m)) + level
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


# --------------------------------------------------------------------------
# Two-stage LightGBM (common practice in day-ahead price forecasting, e.g. the
# fundamental "weather -> renewables -> residual load -> price" chain)
# --------------------------------------------------------------------------
GEN = ("gen_wind_onshore", "gen_wind_offshore", "gen_solar")
WEATHER_PREFIXES = ("ws_", "dir_", "dif_", "ec_", "rad_mean", "ws3_mean", "ws_mean", "run_age_h")


class LightGBM2Stage:
    """Stage 1: weather forecast -> wind onshore / offshore / PV generation [MW]
    (one LightGBM each, trained on ENTSO-E actual generation).  Stage 2: price
    from the predicted renewables, residual load, load, price lags and rolling
    statistics, gas / EUA and calendar, pooled over all quarter hours.

    No target transform (trees are scale invariant), fixed untuned
    hyperparameters (no early stopping on tiny validation sets), strong
    regularisation for ~50 training days.  Stage-2 training uses out-of-fold
    stage-1 predictions (5 folds by day), so the price model sees renewables
    forecasts with realistic errors instead of in-sample fits.
    """

    name = "lightgbm_2stage"
    stage1_params = dict(objective="regression", learning_rate=0.05, n_estimators=300, num_leaves=15,
                         min_child_samples=100, colsample_bytree=0.7, subsample=0.8, subsample_freq=1,
                         reg_lambda=1.0, verbose=-1, random_state=0)
    stage2_params = dict(objective="regression", learning_rate=0.03, n_estimators=500, num_leaves=15,
                         min_child_samples=50, colsample_bytree=0.8, subsample=0.8, subsample_freq=1,
                         reg_lambda=1.0, verbose=-1, random_state=0)

    @staticmethod
    def _weather_columns(rows):
        return [c for c in rows.columns if c.startswith(WEATHER_PREFIXES)] + ["mtu", "hour"]

    def _stage1(self, rows, oof: bool) -> pd.DataFrame:
        import lightgbm as lgb

        out = pd.DataFrame(index=rows.index)
        for target in GEN:
            if oof:
                pred = pd.Series(np.nan, index=rows.index)
                days = np.sort(rows["day"].unique())
                for fold in np.array_split(days, 5):
                    hold = rows["day"].isin(fold).to_numpy()
                    fit = rows[~hold & rows[target].notna().to_numpy()]
                    model = lgb.LGBMRegressor(**self.stage1_params).fit(fit[self.weather], fit[target])
                    pred[hold] = model.predict(rows.loc[hold, self.weather])
            else:
                pred = pd.Series(self.stage1[target].predict(rows[self.weather]), index=rows.index)
            out[f"fc_{target[4:]}"] = pred.clip(lower=0).to_numpy()
        out["fc_res"] = out.sum(axis=1)
        out["residual_load"] = rows["load"].to_numpy() - out["fc_res"].to_numpy()
        return out

    def _stage2_frame(self, rows, stage1):
        keep = [c for c in row_columns(rows) if c not in self.weather or c in ("mtu", "hour")]
        keep += ["ws_mean", "rad_mean"]
        return pd.concat([rows[keep], stage1], axis=1)

    def fit(self, rows, days):
        import lightgbm as lgb

        self.weather = self._weather_columns(rows)
        self.stage1 = {}
        for target in GEN:
            fit = rows[rows[target].notna()]
            self.stage1[target] = lgb.LGBMRegressor(**self.stage1_params).fit(fit[self.weather], fit[target])
        rows = rows[rows["y"].notna()]
        X = self._stage2_frame(rows, self._stage1(rows, oof=True))
        self.columns = list(X.columns)
        self.model = lgb.LGBMRegressor(**self.stage2_params).fit(X, rows["y"])
        return self

    def predict(self, rows, days) -> pd.Series:
        X = self._stage2_frame(rows, self._stage1(rows, oof=False))[self.columns]
        return pd.Series(self.model.predict(X), index=rows.index)

    def importance(self, top: int = 10) -> pd.Series:
        gain = self.model.booster_.feature_importance("gain")
        return pd.Series(gain / gain.sum(), index=self.columns).sort_values(ascending=False).head(top)
