"""Train, validate (time-based), and write validation_predictions.csv + December chart predictions.
Usage:  python src/train.py"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from features import build, daily_market_table
from models import REGISTRY, SEED

ROOT = Path(__file__).resolve().parents[1]
D, OUT = ROOT / "data", ROOT / "outputs"
OUT.mkdir(exist_ok=True)

train = pd.read_csv(D / "train_test.csv")
val = pd.read_csv(D / "validation.csv")
dec = pd.read_csv(D / "december_chart_inputs.csv")
tmpl = pd.read_csv(D / "validation_predictions_template.csv")

# ---------------- December chart inputs: add coordinates + date-level market signals ----------------
coords = pd.concat([
    train[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1),
    train[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1),
]).drop_duplicates("city").set_index("city")
dec_in = dec.drop(columns="predicted_rate").copy()
for side in ["pickup", "delivery"]:
    dec_in[f"{side}_lat"] = coords.loc[dec_in[side], "lat"].values
    dec_in[f"{side}_lon"] = coords.loc[dec_in[side], "lon"].values
dec_in["market_index"] = np.nan  # filled from the December daily mean in validation.csv (unlabeled feature)

daily = daily_market_table(train, val)  # label-free, trailing windows only
X = build(train, daily)
y_log = np.log(train["posted_rate"].values)
dates = pd.to_datetime(train["date"])


def metrics(y, p, df):
    ape = np.abs(p - y) / y
    rpm = y / df["distance"].values
    clean = (rpm > 1.2) & (rpm < 5)  # excludes suspected random label glitches
    return {"MAE": np.mean(np.abs(p - y)), "RMSE": np.sqrt(np.mean((p - y) ** 2)), "MAPE_%": 100 * ape.mean(),
            "MedAPE_%": 100 * np.median(ape), "MAE_clean": np.mean(np.abs(p - y)[clean])}


# ---------------- time-based rolling-origin validation ----------------
FOLDS = [("2025-07-01", "2025-08-31"), ("2025-09-01", "2025-10-31")]
rows = []
for name, make in REGISTRY.items():
    for a, b in FOLDS:
        tr = (dates < a).values
        te = ((dates >= a) & (dates <= b)).values
        m = make().fit(X[tr], y_log[tr])
        p = np.exp(m.predict(X[te]))
        rows.append({"model": name, "fold": f"{a}..{b}", **metrics(train.loc[te, "posted_rate"].values, p, train[te])})
cv = pd.DataFrame(rows)
summary = cv.drop(columns="fold").groupby("model").mean().sort_values("MAE")
print("== Rolling-origin time CV (mean of 2 folds; train strictly before the validation window) ==")
print(summary.round(2).to_string())
cv.to_csv(OUT / "cv_by_fold.csv", index=False)
summary.to_csv(OUT / "cv_summary.csv")

# ---------------- cold-start check: 8 cities never seen in training ----------------
cities = sorted(set(train.pickup) | set(train.delivery))
held = set(np.random.RandomState(SEED).choice(cities, 8, replace=False))
touch = (train.pickup.isin(held) | train.delivery.isin(held)).values
a, b = FOLDS[-1]
tr = (dates < a).values & ~touch
te = ((dates >= a) & (dates <= b)).values & touch
cs = []
for name in ["baseline_median_rpm", "hgb_absolute", "hybrid_huber_hgb"]:
    m = REGISTRY[name]().fit(X[tr], y_log[tr])
    cs.append({"model": name, **metrics(train.loc[te, "posted_rate"].values, np.exp(m.predict(X[te])), train[te])})
cs = pd.DataFrame(cs).set_index("model")
print(f"\n== Cold-start: {len(held)} held-out cities {sorted(held)} ==")
print(cs.round(2).to_string())
cs.to_csv(OUT / "cold_start.csv")

# ---------------- final model: refit on ALL labeled data ----------------
best = "hybrid_huber_hgb"
final = REGISTRY[best]().fit(X, y_log)

pred_val = np.exp(final.predict(build(val, daily)))
sub = pd.DataFrame({"load_id": val.load_id, "predicted_rate": pred_val.round(2)})
sub = tmpl[["load_id"]].merge(sub, on="load_id", how="left")
assert len(sub) == 12000 and sub.predicted_rate.notna().all() and (sub.predicted_rate > 0).all()
sub.to_csv(ROOT / "validation_predictions.csv", index=False)

dec_out = dec.copy()
dec_out["predicted_rate"] = np.exp(final.predict(build(dec_in, daily))).round(2)
dec_out.to_csv(D / "december_chart_inputs.csv", index=False)  # completed in place, as the README asks

print(f"\nSelected model: {best}")
print("December chart predictions: min %.0f max %.0f" % (dec_out.predicted_rate.min(), dec_out.predicted_rate.max()))
print("Validation predictions: mean $%.0f, mean $/mile %.2f (train mean $/mile %.2f)" % (
    pred_val.mean(), (pred_val / val.distance).mean(), (train.posted_rate / train.distance).mean()))
json.dump({"selected_model": best, "folds": FOLDS}, open(OUT / "run_info.json", "w"))
