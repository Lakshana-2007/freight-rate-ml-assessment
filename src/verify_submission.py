"""Step 5: independent checks of the submission files (in addition to score.py).
Usage: python src/verify_submission.py"""
import sys, subprocess
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
ok = True
def check(cond, msg):
    global ok; ok &= bool(cond); print(("PASS  " if cond else "FAIL  ") + msg)

pred = pd.read_csv(ROOT / "validation_predictions.csv")
val = pd.read_csv(ROOT / "data" / "validation.csv"); tmpl = pd.read_csv(ROOT / "data" / "validation_predictions_template.csv")
check(list(pred.columns) == ["load_id", "predicted_rate"], "columns are exactly load_id,predicted_rate")
check(len(pred) == 12000, f"12,000 rows (got {len(pred)})")
check(pred.load_id.is_unique, "load_id values are unique")
check(set(pred.load_id) == set(val.load_id) == set(tmpl.load_id), "load_ids match validation.csv and the template")
check(list(pred.load_id) == list(tmpl.load_id), "row order matches the template")
check(pred.predicted_rate.notna().all() and np.isfinite(pred.predicted_rate).all(), "no missing / non-finite predictions")
check((pred.predicted_rate > 0).all(), f"all predicted rates positive (min {pred.predicted_rate.min():.2f})")
rpm = pred.merge(val[["load_id", "distance"]], on="load_id").eval("predicted_rate/distance")
check(0.8 < rpm.min() and rpm.max() < 15, f"predicted $/mile plausible (min {rpm.min():.2f}, median {rpm.median():.2f}, max {rpm.max():.2f})")

dec = pd.read_csv(ROOT / "data" / "december_chart_inputs.csv")
check(len(dec) == 31 and set(pd.to_datetime(dec.date)) == set(pd.date_range("2025-12-01", "2025-12-31")), "31 December rows, one per day")
check(dec.predicted_rate.notna().all() and (dec.predicted_rate > 0).all(), f"December rates positive (range {dec.predicted_rate.min():.0f}-{dec.predicted_rate.max():.0f})")
check(list(dec.columns) == ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"], "December columns/order unchanged")

r = subprocess.run([sys.executable, str(ROOT / "score.py"), "--predictions", str(ROOT / "validation_predictions.csv"),
                    "--december-predictions", str(ROOT / "data" / "december_chart_inputs.csv"), "--output-dir", str(ROOT / "scorer_results")],
                   capture_output=True, text=True)
print(r.stdout.strip()); check(r.returncode == 0, f"score.py exit code 0 {r.stderr.strip()}")
png = ROOT / "scorer_results" / "candidate_december.png"
check(png.is_file() and png.stat().st_size > 10_000, f"chart exists ({png.stat().st_size if png.is_file() else 0:,} bytes)")
print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED"); sys.exit(0 if ok else 1)
