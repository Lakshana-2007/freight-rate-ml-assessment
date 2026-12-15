"""Step 3: repeated cold-start validation.
Each seed shuffles the 64 train cities into 8 disjoint groups of 8 (like the 8 unseen cities in validation).
For every group and every time fold: train WITHOUT any load touching the group (and only on earlier dates),
then score loads in the fold window that touch the group.  A 'warm' reference model trained on all cities
is scored on the very same rows, so the cold-start penalty is measured on identical test rows.
Usage: python src/cold_start.py --seeds 1 2 3      then      python src/cold_start.py --aggregate"""
import argparse
import numpy as np
import pandas as pd
from evaluation import load, fold_masks, metrics, ROOT
from models import REGISTRY

MODELS = ["baseline_median_rpm", "hgb_absolute", "hybrid_huber_hgb"]
OUTF = ROOT / "outputs" / "cold_start_runs.csv"

ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, nargs="*", default=[]); ap.add_argument("--aggregate", action="store_true")
args = ap.parse_args()

if args.seeds:
    train, val, daily, X, y_log, dates = load()
    cities = np.array(sorted(set(train.pickup) | set(train.delivery)))
    rows = []
    for seed in args.seeds:
        order = np.random.RandomState(seed).permutation(cities)
        groups = np.array_split(order, 8)
        for fold, tr_t, te_t in fold_masks(dates):
            warm = {n: REGISTRY[n]().fit(X[tr_t], y_log[tr_t]) for n in MODELS}   # all cities known
            for gi, g in enumerate(groups):
                touch = (train.pickup.isin(g) | train.delivery.isin(g)).values
                te = te_t & touch
                if te.sum() < 50: continue
                tr = tr_t & ~touch
                y = train.loc[te, "posted_rate"].values; dist = train.loc[te, "distance"].values
                for n in MODELS:
                    cold = REGISTRY[n]().fit(X[tr], y_log[tr])
                    for kind, mdl in (("cold", cold), ("warm", warm[n])):
                        m = metrics(y, np.exp(mdl.predict(X[te])), dist)
                        rows.append({"seed": seed, "group": gi, "fold": fold, "model": n, "kind": kind, "n": int(te.sum()), **m})
        print("seed", seed, "done", flush=True)
    new = pd.DataFrame(rows)
    old = pd.read_csv(OUTF) if OUTF.exists() else pd.DataFrame()
    pd.concat([old[~old.seed.isin(args.seeds)] if len(old) else old, new]).to_csv(OUTF, index=False)

if args.aggregate:
    d = pd.read_csv(OUTF)
    print("seeds:", sorted(d.seed.unique()), "| evaluations per model/kind:", len(d[(d.model == MODELS[0]) & (d.kind == 'cold')]))
    cols = ["MAE", "MedAPE_%", "MAE_clean", "MAPE_%"]
    g = d.groupby(["model", "kind"])[cols].agg(["mean", "std"]).round(2)
    print(g.to_string())
    # per-evaluation paired comparison of cold-start accuracy: hybrid vs hgb_absolute
    c = d[d.kind == "cold"].pivot_table(index=["seed", "group", "fold"], columns="model", values=["MAE", "MedAPE_%"])
    for met in ["MAE", "MedAPE_%"]:
        diff = c[met]["hybrid_huber_hgb"] - c[met]["hgb_absolute"]
        print(f"{met}: hybrid beats hgb_absolute in {(diff < 0).mean()*100:.0f}% of {len(diff)} cold-start evaluations; mean diff {diff.mean():.2f}")
    pen = d.pivot_table(index=["model", "seed", "group", "fold"], columns="kind", values=["MAE", "MedAPE_%"])
    out = []
    for n in MODELS:
        s = pen.loc[n]
        out.append({"model": n, "MAE_cold": s["MAE"]["cold"].mean(), "MAE_warm": s["MAE"]["warm"].mean(),
                    "MAE_penalty_%": 100 * (s["MAE"]["cold"].mean() / s["MAE"]["warm"].mean() - 1),
                    "MedAPE_cold": s["MedAPE_%"]["cold"].mean(), "MedAPE_warm": s["MedAPE_%"]["warm"].mean()})
    p = pd.DataFrame(out).set_index("model").round(2); print("\n== cold-start penalty on identical rows ==\n", p.to_string())
    g.to_csv(ROOT / "outputs" / "cold_start_summary.csv"); p.to_csv(ROOT / "outputs" / "cold_start_penalty.csv")
