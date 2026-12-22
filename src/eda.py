"""Writes docs/eda_findings.md from the cleaned orders.  Run:
    python -m src.eda
"""

import pandas as pd

from src.data import PROCESSED_DIR, ROOT, iqr_fences

from src.report_utils import to_md as md

COLUMNS = ["order_value_inr", "delivery_distance_km", "actual_delivery_min", "restaurant_rating"]

SKEW_REASONS = {
    "order_value_inr": "a few very large orders (including the injected INR 4,500 to 9,000 ones) stretch the right tail while most orders are small.",
    "delivery_distance_km": "distances follow a gamma shape, so most deliveries are short and a few are very far.",
    "actual_delivery_min": "a small share of orders get a very long extra delay, which pulls out a right tail.",
    "restaurant_rating": "ratings are capped at 5.0 and bunch up near 4, so the tail is short.",
}


# def md(table, **kwargs):
#     return table.to_markdown(floatfmt=".3f", **kwargs)


def five_number_summary(df):
    rows = {}
    for col in COLUMNS:
        rows[col] = df[col].quantile([0, 0.25, 0.5, 0.75, 1.0]).to_numpy()
    return pd.DataFrame(rows, index=["min", "q1", "median", "q3", "max"]).T


def outlier_counts(df):
    rows = []
    for col in COLUMNS:
        low, high = iqr_fences(df[col])
        rows.append({
            "column": col,
            "lower_fence": low,
            "upper_fence": high,
            "below_lower": int((df[col] < low).sum()),
            "above_upper": int((df[col] > high).sum()),
            "total_outliers": int(((df[col] < low) | (df[col] > high)).sum()),
        })
    return pd.DataFrame(rows).set_index("column")


def refund_rate_by(df, col):
    grouped = df.groupby(col)["refund_requested"].agg(orders="count", refund_rate_pct="mean")
    grouped["refund_rate_pct"] *= 100
    return grouped


def main():
    df = pd.read_csv(PROCESSED_DIR / "orders_clean.csv")

    summary = five_number_summary(df)
    skews = df[COLUMNS].skew().rename("skewness")
    most_skewed = skews.abs().idxmax()

    numeric = df.assign(is_high_value_order=df["is_high_value_order"].astype(int)).select_dtypes("number")
    corr = numeric.corrwith(numeric["refund_requested"]).drop("refund_requested")
    corr = corr.reindex(corr.abs().sort_values(ascending=False).index).rename("correlation_with_refund")

    overall_rate = 100 * df["refund_requested"].mean()

    text = f"""# EDA findings

Written by `python -m src.eda`. The numbers come from `data/processed/orders_clean.csv`
({len(df)} unique orders, missing ratings and ages filled with the median).
Overall refund rate: {overall_rate:.3f} percent.

## (a) Five-number summary

{md(summary)}

Skewness of the four columns:

{md(skews)}

Most skewed: **{most_skewed}** (skewness {skews[most_skewed]:.3f}). Reason: {SKEW_REASONS[most_skewed]}

## (b) Outliers by the 1.5 x IQR rule

Lower fence = Q1 - 1.5*IQR, upper fence = Q3 + 1.5*IQR.

{md(outlier_counts(df))}

## (c) Correlation of numeric columns with refund_requested

Sorted by absolute value. `is_high_value_order` is counted as 0/1.

{md(corr.to_frame())}

## (d) Refund rate by group

**By city_tier**

{md(refund_rate_by(df, "city_tier"))}

**By payment_mode**

{md(refund_rate_by(df, "payment_mode"))}

**By weather**

{md(refund_rate_by(df, "weather"))}
"""
    (ROOT / "docs" / "eda_findings.md").write_text(text, encoding="utf-8")
    print("wrote docs/eda_findings.md")


if __name__ == "__main__":
    main()