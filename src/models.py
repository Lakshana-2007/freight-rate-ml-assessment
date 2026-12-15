"""Models. All predict log(posted_rate); losses are robust because ~1.4% of labels are random
x0.2-0.4 / x2.4-4.7 glitches that no feature can predict (AUC 0.49)."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.preprocessing import StandardScaler

SEED = 42
TREE_COLS_DROP = []  # all engineered columns are used by the tree stage


def linear_design(X: pd.DataFrame) -> pd.DataFrame:
    """Log-log structure of freight pricing: rate ~ distance^a * weight^b * equipment * market * quote."""
    L = pd.DataFrame({
        "ld": X.log_distance, "ld2": X.log_distance ** 2, "w": np.log(X.weight),
        "mk": np.log(X.market_index), "qs": np.log(X.quote_signal),
        "f": X.eq_Flatbed, "r": X.eq_Reefer, "sh": X.short_haul, "det": np.log(X.detour),
    })
    L["f_ld"] = L.f * L.ld
    L["r_ld"] = L.r * L.ld
    return L


def _hgb(loss="absolute_error", **kw):
    p = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=60,
             l2_regularization=1.0, early_stopping=False, random_state=SEED)
    p.update(kw)
    return HistGradientBoostingRegressor(loss=loss, **p)


class HybridModel:
    """Huber log-linear backbone (extrapolates, robust to glitches) + L1 gradient boosting on its residuals
    (captures geography/lane effects, weekday and the time level)."""
    def fit(self, X, y_log):
        L = linear_design(X)
        self.sc = StandardScaler().fit(L)
        self.lin = HuberRegressor(epsilon=1.2, alpha=1e-4, max_iter=500).fit(self.sc.transform(L), y_log)
        base = self.lin.predict(self.sc.transform(L))
        self.cols = list(X.columns)
        self.gbm = _hgb().fit(X[self.cols], y_log - base)
        return self

    def predict(self, X):
        base = self.lin.predict(self.sc.transform(linear_design(X)))
        return base + self.gbm.predict(X[self.cols])


class RidgeLog:
    def fit(self, X, y_log):
        self.sc = StandardScaler().fit(linear_design(X)); self.m = Ridge(alpha=1.0).fit(self.sc.transform(linear_design(X)), y_log); return self
    def predict(self, X): return self.m.predict(self.sc.transform(linear_design(X)))


class HGB:
    def __init__(self, loss): self.loss = loss
    def fit(self, X, y_log):
        self.m = _hgb(self.loss, max_iter=600, max_leaf_nodes=31, min_samples_leaf=40).fit(X, y_log); return self
    def predict(self, X): return self.m.predict(X)


class MedianRPM:
    """Naive baseline: median $/mile by equipment x distance bucket."""
    BINS = [0, 150, 300, 500, 1000, 2000, 5000]
    def _key(self, X):
        eq = np.where(X.eq_Flatbed == 1, "F", np.where(X.eq_Reefer == 1, "R", "D"))
        return pd.Series(eq, index=X.index) + pd.cut(X.distance, self.BINS).astype(str)
    def fit(self, X, y_log):
        self.rpm = pd.Series(np.exp(y_log) / X.distance.values, index=X.index).groupby(self._key(X)).median(); return self
    def predict(self, X):
        r = self._key(X).map(self.rpm).fillna(self.rpm.median())
        return np.log(r.values * X.distance.values)


class CatBoostModel:
    """CatBoost on the same engineered features and log target. loss: 'MAE' (robust) or 'RMSE'."""
    def __init__(self, loss="MAE", residual_on_huber=False):
        self.loss, self.residual = loss, residual_on_huber
    def _cb(self):
        from catboost import CatBoostRegressor
        return CatBoostRegressor(loss_function=self.loss, iterations=800, learning_rate=0.08, depth=6,
                                 l2_leaf_reg=3, random_seed=SEED, verbose=False, thread_count=-1)
    def fit(self, X, y_log):
        self.cols = list(X.columns)
        if self.residual:  # identical backbone as the hybrid, only the boosting stage differs
            L = linear_design(X); self.sc = StandardScaler().fit(L)
            self.lin = HuberRegressor(epsilon=1.2, alpha=1e-4, max_iter=500).fit(self.sc.transform(L), y_log)
            y_log = y_log - self.lin.predict(self.sc.transform(L))
        self.m = self._cb().fit(X[self.cols], y_log); return self
    def predict(self, X):
        p = self.m.predict(X[self.cols])
        if self.residual: p = p + self.lin.predict(self.sc.transform(linear_design(X)))
        return p


REGISTRY = {
    "baseline_median_rpm": MedianRPM,
    "ridge_log": RidgeLog,
    "hgb_squared": lambda: HGB("squared_error"),
    "hgb_absolute": lambda: HGB("absolute_error"),
    "hybrid_huber_hgb": HybridModel,
}
# Optional comparison models (need `catboost`); not used by the final pipeline unless they win.
EXTRA = {
    "catboost_mae": lambda: CatBoostModel("MAE"),
    "catboost_rmse": lambda: CatBoostModel("RMSE"),
    "hybrid_huber_catboost": lambda: CatBoostModel("MAE", residual_on_huber=True),
}
