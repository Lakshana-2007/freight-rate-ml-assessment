"""Step 2: CatBoost vs the selected hybrid on EXACTLY the same folds, features, target and metrics."""
import time
import pandas as pd
import numpy as np
from evaluation import load, fold_masks, metrics, ROOT
from models import REGISTRY, EXTRA, SEED

train, val, daily, X, y_log, dates = load()
cands = {"hybrid_huber_hgb": REGISTRY["hybrid_huber_hgb"], "hgb_absolute": REGISTRY["hgb_absolute"], **EXTRA}
rows = []
for name, make in cands.items():
    for fold, tr, te in fold_masks(dates):
        t0 = time.time()
        p = np.exp(make().fit(X[tr], y_log[tr]).predict(X[te]))
        m = metrics(train.loc[te, "posted_rate"].values, p, train.loc[te, "distance"].values)
        rows.append({"model": name, "fold": fold, **m, "fit_sec": time.time() - t0})
        print(name, fold, {k: round(float(v), 2) for k, v in m.items()}, flush=True)
df = pd.DataFrame(rows)
df.to_csv(ROOT / "outputs" / "catboost_comparison_by_fold.csv", index=False)
summ = df.drop(columns="fold").groupby("model").mean().sort_values("MAE")
summ["MAE_fold_gap"] = df.groupby("model").MAE.agg(lambda s: s.max() - s.min())
summ.to_csv(ROOT / "outputs" / "catboost_comparison_summary.csv")
print("\n== mean of the two folds (identical splits/features/target) ==\n", summ.round(2).to_string())
