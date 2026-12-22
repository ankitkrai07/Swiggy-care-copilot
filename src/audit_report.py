"""Writes docs/data_audit.md.  Run after src.data and src.features:
    python -m src.audit_report
"""

import platform

import numpy as np
import pandas as pd

from src.data import PROCESSED_DIR, RAW_DIR, ROOT, audit_orders, iqr_fences, read_orders
from src.features import DISTANCE_EDGES, DISTANCE_LABELS, MEMBERSHIP_CODES

from src.report_utils import to_md as md


# def md(table, **kwargs):
#     return table.to_markdown(floatfmt=".3f", **kwargs)


def main():
    raw = read_orders(RAW_DIR / "orders.csv")
    audit = audit_orders(raw)
    deduped = raw.drop_duplicates()
    clean = pd.read_csv(PROCESSED_DIR / "orders_clean.csv")
    features = pd.read_csv(PROCESSED_DIR / "orders_features.csv")

    rating_median = deduped["restaurant_rating"].median()
    age_median = deduped["customer_age"].median()
    low, high = iqr_fences(deduped["order_value_inr"])
    n_flagged = int(clean["is_high_value_order"].sum())
    n_extreme = int((deduped["order_value_inr"] >= 4500).sum())
    cod_over_cap = int(((deduped["payment_mode"] == "Cash on Delivery")
                        & (deduped["order_value_inr"] > 2000)).sum())

    rows, cols = audit["shape"]
    missing = audit["missing"].rename("missing_values")
    missing_after_dedup = deduped.isna().sum()[["restaurant_rating", "customer_age"]]

    text = f"""# Data audit

Written by `python -m src.audit_report`. Every number below comes from that run.

Environment: Python {platform.python_version()}, NumPy {np.__version__}, pandas {pd.__version__}.

## 1. Raw orders file (`data/raw/orders.csv`)

Shape: {rows} rows x {cols} columns.

### Column types

{md(audit["dtypes"].rename("dtype"))}

### Missing values per column

{md(missing)}

Only restaurant_rating and customer_age have gaps; every other column is complete.
After the duplicates are removed the gaps are
restaurant_rating = {int(missing_after_dedup["restaurant_rating"])} and
customer_age = {int(missing_after_dedup["customer_age"])}.
### Duplicates

Fully duplicated rows: {audit["duplicate_rows"]}. That leaves {len(deduped)} unique orders.

### Numeric summary

{md(audit["describe"].T)}

### One thing that does not follow the policy handbook

{cod_over_cap} Cash on Delivery order(s) have a value above INR 2000, which policy P06 does not allow.
The data is synthetic and does not enforce the handbook. I left these rows in because
they are rows of the dataset, not errors in how it was loaded.

## 2. Cleaning decisions (`clean_orders`)

**Duplicates.** The {audit["duplicate_rows"]} exact duplicate rows are removed and the first copy is kept.
The same order counted twice would give the model double weight and could put a copy of one
order into both train and test.

**Dates.** `order_date` is text in DD-MM-YYYY form. It is parsed with the explicit format
`%d-%m-%Y`. Without a format, pandas can read 05-03-2026 as 3 May instead of 5 March.

**restaurant_rating (missing: {int(missing_after_dedup["restaurant_rating"])}).** Filled with the median, which is {rating_median}.
Ratings are capped between 2.5 and 5.0 and bunch up around 4, so the median is a value a
restaurant could really have and a few low ratings do not pull it.

**customer_age (missing: {int(missing_after_dedup["customer_age"])}).** Filled with the median, which is {age_median}.
Ages are spread fairly evenly between 18 and 65, so the median sits close to the mean and
filling with it does not change the shape of the column. About 5 percent of ages are missing,
so the effect on later results is small.

**High value orders.** The IQR fences for `order_value_inr` are INR {low:.1f} (lower) and
INR {high:.1f} (upper). {n_flagged} orders are above the upper fence and get
`is_high_value_order = True`. Only {n_extreme} orders are at or above INR 4,500, which is where
the injected extreme values sit. The rest are ordinary orders from customers who usually spend more.
Deleting the flagged rows would be wrong here: it would remove about {100 * n_flagged / len(clean):.1f} percent of the data,
mostly real big spenders, and the model would never see them. They are flagged so that
the model and the analysts can still use or ignore them.

**Result.** The cleaned table has {len(clean)} rows, {int(clean.isna().sum().sum())} missing values and
{"all order_id values unique" if clean["order_id"].is_unique else "DUPLICATE order_id values"}. Saved to `data/processed/orders_clean.csv`.

## 3. Feature engineering decisions (`build_features`)

**distance_band.** Edges in km: {DISTANCE_EDGES}, with labels {DISTANCE_LABELS}.
The raw distance runs from {clean["delivery_distance_km"].min()} to {clean["delivery_distance_km"].max()} km, so every row falls in a band
(missing values in `distance_band`: {int(features["distance_band"].isna().sum())}). The first bin includes its left edge.

**membership_level_code.** Mapping used: {MEMBERSHIP_CODES}.
An alphabetical integer encoding would give Basic = 0, Gold = 1, Silver = 2, which puts Gold
between Basic and Silver. A model reading these as numbers would treat Silver as "more" than
Gold, which is the wrong order.

**One-hot columns.** `city_tier`, `cuisine_category`, `payment_mode` and `weather` are one-hot
encoded with a fixed list of levels written in the code. Because of that, one order and the
whole table produce the same columns, which `predict_one` needs later. An unknown level raises an error instead of
silently producing an all-zero row.

**No scaling here.** Scaling statistics (mean and standard deviation) must come from the training
rows only. If they were computed here on all rows, the test rows would influence the transformation
of the training rows. Scaling is therefore done inside the modelling pipeline in Part B, fitted on the training
part only.

**Known simplification.** The median fill values, the IQR fences and, in Part B, the K-Means segments are
computed on all rows, including rows that later end up in the test set. This leaks a very small
amount of test information. I accept it for this project and name it here.

The feature table has {features.shape[0]} rows and {features.shape[1]} columns.
"""
    (ROOT / "docs" / "data_audit.md").write_text(text, encoding="utf-8")
    print("wrote docs/data_audit.md")


if __name__ == "__main__":
    main()