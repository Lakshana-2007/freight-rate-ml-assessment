"""Shared evaluation helpers so every experiment uses identical folds, features and metrics."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from features import build, daily_market_table

ROOT = Path(__file__).resolve().parents[1]
FOLDS = [("2025-07-01", "2025-08-31"), ("2025-09-01", "2025-10-31")]
CLEAN_RPM = (1.2, 5.0)  # $/mile band used only for the diagnostic "clean" MAE


def load():
    train = pd.read_csv(ROOT / "data" / "train_test.csv")
    val = pd.read_csv(ROOT / "data" / "validation.csv")
    daily = daily_market_table(train, val)
    X = build(train, daily)
    y_log = np.log(train["posted_rate"].values)
    dates = pd.to_datetime(train["date"])
    return train, val, daily, X, y_log, dates


def metrics(y, p, distance):
    ape = np.abs(p - y) / y
    rpm = y / distance
    clean = (rpm > CLEAN_RPM[0]) & (rpm < CLEAN_RPM[1])
    return {"MAE": np.mean(np.abs(p - y)), "RMSE": np.sqrt(np.mean((p - y) ** 2)),
            "MAPE_%": 100 * ape.mean(), "MedAPE_%": 100 * np.median(ape),
            "MAE_clean": np.mean(np.abs(p - y)[clean])}


def fold_masks(dates):
    for a, b in FOLDS:
        yield f"{a}..{b}", (dates < a).values, ((dates >= a) & (dates <= b)).values
