"""Step 4: evidence for the "random label glitch" claim, the AUC of 0.49, and the limits of MAE_clean.
Residuals come from 5-fold *random* out-of-fold predictions (this is a noise-detection diagnostic, not a forecast)."""
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from evaluation import load, fold_masks, metrics, ROOT, CLEAN_RPM
from models import REGISTRY

train, val, daily, X, y_log, dates = load()
y = train.posted_rate.values; dist = train.distance.values
# ---- 1. out-of-fold residuals of the final model
res = np.zeros(len(y))
for a, b in KFold(5, shuffle=True, random_state=0).split(X):
    res[b] = y_log[b] - REGISTRY["hybrid_huber_hgb"]().fit(X.iloc[a], y_log[a]).predict(X.iloc[b])
ratio = np.exp(res)
print("== 1. Residual distribution (actual / predicted rate) ==")
print(pd.Series(ratio).describe(percentiles=[.01, .05, .25, .5, .75, .95, .99]).round(3).to_string())
print("\nThreshold sweep: share of rows with |log ratio| above threshold (stable plateau => a separate glitch population)")
for th in [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.60]:
    print(f"  |log r|>{th:.2f}: {np.mean(np.abs(res) > th)*100:5.2f}%   (up {np.mean(res > th)*100:.2f}%, down {np.mean(res < -th)*100:.2f}%)")
glitch = np.abs(res) > 0.3
print(f"\nGlitch definition |log r|>0.30: {glitch.mean()*100:.2f}% of rows ({glitch.sum()} of {len(y)})")
print("  ratio of glitch rows: down-glitches range %.2f-%.2f, up-glitches %.2f-%.2f" % (
    ratio[res < -0.3].min(), ratio[res < -0.3].max(), ratio[res > 0.3].min(), ratio[res > 0.3].max()))
print("  histogram of ratios outside [0.77,1.3]:", dict(zip(["<.3", ".3-.4", ".4-.5", ".5-.77", "1.3-2", "2-3", "3-4", ">4"],
      np.histogram(ratio[(ratio < 0.77) | (ratio > 1.3)], bins=[0, .3, .4, .5, .77, 2, 3, 4, 99])[0].tolist())))
print("  by month:", train.assign(g=glitch).groupby(pd.to_datetime(train.date).dt.month).g.mean().round(4).to_dict())
print("  by equipment:", train.assign(g=glitch).groupby("equipment").g.mean().round(4).to_dict())

# ---- 2. can features predict glitches?  repeated stratified CV AUC vs permutation baseline
aucs, perm = [], []
for seed in range(3):
    p = np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, glitch):
        p[b] = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.05, random_state=seed).fit(X.iloc[a], glitch[a]).predict_proba(X.iloc[b])[:, 1]
    aucs.append(roc_auc_score(glitch, p))
    perm.append(roc_auc_score(np.random.RandomState(seed).permutation(glitch), p))
print(f"\n== 2. AUC for predicting glitch rows from features: {np.mean(aucs):.3f} (repeats: {np.round(aucs,3).tolist()}); "
      f"shuffled-label baseline {np.mean(perm):.3f}.  0.5 = no signal.")
nw = (train.weight < 0).values
print(f"   Weak exception: negative-weight rows have a glitch rate of {glitch[nw].mean()*100:.1f}% vs {glitch[~nw].mean()*100:.1f}% (n={nw.sum()}).")

# ---- 3. MAE_clean: definition, overlap with residual-based glitches, limitations
rpm = y / dist
mask = (rpm > CLEAN_RPM[0]) & (rpm < CLEAN_RPM[1])
print(f"\n== 3. MAE_clean = MAE on loads with ${CLEAN_RPM[0]} < rate/mile < ${CLEAN_RPM[1]} (uses the LABEL to filter) ==")
print(f"   rows kept {mask.mean()*100:.2f}%;  residual-glitch rows removed by the mask: {(glitch & ~mask).sum()/glitch.sum()*100:.1f}%; "
      f"glitch rows left inside the mask: {(glitch & mask).sum()} ({(glitch & mask).mean()*100:.2f}% of all rows);  "
      f"non-glitch rows wrongly excluded: {(~glitch & ~mask).sum()} ({(~glitch & ~mask).mean()*100:.2f}%)")
print("   rate/mile band of non-glitch rows excluded, by distance bucket (short hauls legitimately have high $/mile):")
ex = train[(~glitch) & (~mask)]
print("   ", ex.groupby(pd.cut(ex.distance, [0, 150, 300, 500, 1000, 5000])).size().to_dict())
# MAE under the alternative, residual-based (oracle) definition on the time-CV folds
rows = []
for fold, tr, te in fold_masks(dates):
    p = np.exp(REGISTRY["hybrid_huber_hgb"]().fit(X[tr], y_log[tr]).predict(X[te]))
    e = np.abs(p - y[te]); g = glitch[te]; m = mask[te]
    rows.append({"fold": fold, "MAE_all": e.mean(), "MAE_rpm_mask": e[m].mean(), "MAE_residual_oracle": e[~g].mean(), "share_of_MAE_from_glitch_rows": e[g].sum() / e.sum()})
r = pd.DataFrame(rows).set_index("fold"); print("\n", r.round(2).to_string())
r.to_csv(ROOT / "outputs" / "label_noise_mae_decomposition.csv")
print("\nLimitations: (a) MAE_clean filters on the label, so it is a diagnostic and not an achievable test score; Spotter's metric will include any "
      "glitch rows that exist in their labels. (b) The 0.30 cut is a convention; the sweep shows a plateau between ~0.2 and ~0.6. "
      "(c) Residuals depend on the fitted model, so a few real but unusual loads can be flagged. (d) Calling them 'random' rests on the AUC ~0.5 test "
      "and flat rates by month/equipment, not on knowledge of how the data was generated.")
