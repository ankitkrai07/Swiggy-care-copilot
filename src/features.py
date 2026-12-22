"""Feature engineering on the cleaned orders (Part A).

No scaling happens here on purpose. Scaling is done inside the model
pipeline in Part B so it is fitted on the training rows only.
"""

import pandas as pd

from src.data import PROCESSED_DIR

# explicit order, so Basic < Silver < Gold
MEMBERSHIP_CODES = {"Basic": 0, "Silver": 1, "Gold": 2}

# delivery_distance_km runs from 0.4 to 14.0, the edges cover that with room to spare
DISTANCE_EDGES = [0, 2, 4, 6, 9, 15]
DISTANCE_LABELS = ["under_2km", "2_to_4km", "4_to_6km", "6_to_9km", "9km_plus"]

# The levels are fixed here instead of read from the data. That way one order
# (predict_one) and the full table (training) give exactly the same columns.
ONE_HOT_LEVELS = {
    "city_tier": ["Metro", "Tier-2"],
    "cuisine_category": ["North Indian", "South Indian", "Biryani", "Fast Food", "Desserts", "Chinese"],
    "payment_mode": ["UPI", "Card", "Cash on Delivery", "Wallet"],
    "weather": ["Clear", "Rain"],
}


def build_features(df):
    """Take the cleaned orders and return a new table with the model features added.

    All original columns are kept (ids, the target and the raw values), so the
    caller can pick what it needs. Works for one row or for all rows.
    """
    out = df.copy()

    dates = pd.to_datetime(out["order_date"])
    out["order_month"] = dates.dt.month
    out["order_dayofweek"] = dates.dt.day_of_week        # Monday = 0
    out["is_weekend"] = (out["order_dayofweek"] >= 5).astype(int)

    out["delay_min"] = out["actual_delivery_min"] - out["promised_eta_min"]
    out["delay_ratio"] = out["delay_min"] / out["promised_eta_min"]
    out["value_per_item"] = out["order_value_inr"] / out["items_count"]

    band = pd.cut(out["delivery_distance_km"], bins=DISTANCE_EDGES,
                  labels=DISTANCE_LABELS, include_lowest=True)
    if band.isna().any():
        raise ValueError("delivery_distance_km falls outside the distance bands")
    out["distance_band"] = band.astype(str)

    codes = out["membership_level"].map(MEMBERSHIP_CODES)
    if codes.isna().any():
        raise ValueError("unknown membership_level value")
    out["membership_level_code"] = codes.astype(int)

    for col, levels in ONE_HOT_LEVELS.items():
        unknown = set(out[col]) - set(levels)
        if unknown:
            raise ValueError(f"unknown value(s) in {col}: {sorted(unknown)}")
        for level in levels:
            name = f"{col}_{level}".replace(" ", "_")
            out[name] = (out[col] == level).astype(int)

    return out


def main():
    clean = pd.read_csv(PROCESSED_DIR / "orders_clean.csv")
    features = build_features(clean)

    assert features["distance_band"].notna().all()
    assert len(features) == len(clean)

    features.to_csv(PROCESSED_DIR / "orders_features.csv", index=False)
    print("feature table shape:", features.shape)
    print(features["distance_band"].value_counts())


if __name__ == "__main__":
    main()