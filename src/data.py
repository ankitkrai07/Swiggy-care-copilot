"""Reading, auditing and cleaning the raw care data (Part A)."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

# order_date in the raw file is day-month-year text, e.g. 05-03-2026
DATE_FORMAT = "%d-%m-%Y"

# columns that have gaps in the raw file and get a median fill
FILL_COLUMNS = ["restaurant_rating", "customer_age"]


def read_orders(path):
    """Load an orders csv as it is. Dates stay as text until clean_orders runs."""
    return pd.read_csv(path)


def read_tickets(path):
    """Load the tickets csv."""
    return pd.read_csv(path)


def audit_orders(df):
    """Basic health check of an orders table.

    Returns a dict with the shape, the dtype of every column, missing values
    per column, the number of fully duplicated rows and df.describe().
    """
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "duplicate_rows": int(df.duplicated().sum()),
        "describe": df.describe(),
    }


def iqr_fences(series):
    """Lower and upper outlier fences by the 1.5 x IQR rule."""
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


def clean_orders(df):
    """Turn the raw orders table into the clean one used everywhere else.

    - drops exact duplicate rows (first copy is kept)
    - parses order_date with an explicit format
    - fills missing rating and age with the median
    - flags high value orders by the IQR rule instead of deleting them
    """
    out = df.drop_duplicates(keep="first").copy()
    out["order_date"] = pd.to_datetime(out["order_date"], format=DATE_FORMAT)

    # medians are taken after the duplicates are gone, so a repeated row
    # does not count twice
    for col in FILL_COLUMNS:
        out[col] = out[col].fillna(out[col].median())

    low, high = iqr_fences(out["order_value_inr"])
    out["is_high_value_order"] = (out["order_value_inr"] < low) | (out["order_value_inr"] > high)

    return out.reset_index(drop=True)


def main():
    raw = read_orders(RAW_DIR / "orders.csv")
    clean = clean_orders(raw)

    # the brief promises these properties, so stop loudly if they do not hold
    assert len(clean) == 4000, f"expected 4000 rows, got {len(clean)}"
    assert clean.isna().sum().sum() == 0, "there are still missing values"
    assert clean["order_id"].is_unique, "order_id is not unique"

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    clean.to_csv(PROCESSED_DIR / "orders_clean.csv", index=False)
    print("raw shape:", raw.shape)
    print("clean shape:", clean.shape)
    print("high value orders flagged:", int(clean["is_high_value_order"].sum()))


if __name__ == "__main__":
    main()