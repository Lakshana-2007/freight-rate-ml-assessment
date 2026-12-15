"""Cleaning + feature engineering. Everything here uses only information that is
available at prediction time (no labels), so it is safe to apply to train/validation/December."""
import numpy as np
import pandas as pd

EQUIP = ["Dry Van", "Flatbed", "Reefer"]
MAX_WEIGHT = 47_500.0  # observed physical cap in the data


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(a))


def daily_market_table(*frames):
    """Date-level market signals built from unlabeled features of all available loads.
    Same-day mean plus *trailing* (past-only) rolling means, so no future information is used."""
    allx = pd.concat([f[["date", "market_index", "quote_signal"]] for f in frames])
    allx["date"] = pd.to_datetime(allx["date"])
    d = allx.groupby("date").agg(mkt_day=("market_index", "mean"), qs_day=("quote_signal", "mean"))
    full = pd.date_range(d.index.min(), d.index.max(), freq="D")
    d = d.reindex(full)
    d["mkt_day"] = d["mkt_day"].interpolate(limit_direction="both")
    d["qs_day"] = d["qs_day"].interpolate(limit_direction="both")
    d["mkt_7d"] = d["mkt_day"].rolling(7, min_periods=1).mean()
    d["mkt_28d"] = d["mkt_day"].rolling(28, min_periods=1).mean()
    d["mkt_trend"] = d["mkt_day"] - d["mkt_7d"]
    d.index.name = "date"
    return d.reset_index()


def build(df, daily):
    out = pd.DataFrame(index=df.index)
    date = pd.to_datetime(df["date"])
    d = df["distance"].astype(float)
    # weight: sign-flipped rows -> abs; missing -> median + flag
    w = df["weight"].abs().clip(upper=MAX_WEIGHT)
    out["weight_missing"] = w.isna().astype(int)
    out["weight"] = w.fillna(31_000.0)
    out["weight_neg_flag"] = (df["weight"] < 0).astype(int)
    # geometry
    out["distance"] = d
    out["log_distance"] = np.log(d)
    hav = haversine(df.pickup_lat, df.pickup_lon, df.delivery_lat, df.delivery_lon)
    out["detour"] = (d / hav.clip(lower=1)).clip(upper=3)
    for c in ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]:
        out[c] = df[c]
    out["dlat"] = df.delivery_lat - df.pickup_lat
    out["dlon"] = df.delivery_lon - df.pickup_lon
    out["short_haul"] = (d < 300).astype(int)
    # equipment
    for e in EQUIP:
        out["eq_" + e.replace(" ", "")] = (df["equipment"] == e).astype(int)
    # calendar
    # Calendar: weekday (real +/-0.6% effect) and a plain time index. The time index lets the tree
    # models "carry forward" the most recent price level into unseen future dates (Nov/Dec) instead of
    # memorising month/day-of-year, which cannot generalise beyond the training months.
    out["dow"] = date.dt.dayofweek
    out["t"] = (date - pd.Timestamp("2025-01-01")).dt.days
    # market (per-load value, imputed from the day's mean when missing)
    m = daily.set_index("date")
    day = date.map(m["mkt_day"]).astype(float)
    out["market_missing"] = df["market_index"].isna().astype(int)
    out["market_index"] = df["market_index"].fillna(pd.Series(day, index=df.index))
    out["mkt_day"] = day.values
    out["mkt_7d"] = date.map(m["mkt_7d"]).astype(float).values
    out["mkt_28d"] = date.map(m["mkt_28d"]).astype(float).values
    out["mkt_trend"] = date.map(m["mkt_trend"]).astype(float).values
    out["qs_day"] = date.map(m["qs_day"]).astype(float).values
    # quote signal (per load)
    if "quote_signal" in df:
        out["quote_signal"] = df["quote_signal"]
    else:  # December chart rows: only the day's mean is known
        out["quote_signal"] = out["qs_day"]
    out["qs_x_dist"] = out["quote_signal"] * d
    return out
