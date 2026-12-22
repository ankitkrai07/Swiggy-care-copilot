"""Customer segments with K-Means (Part B, task 1).

One row per customer, three behaviour columns, standardised, then K-Means.
The segment is attached to every order of that customer.
"""

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.data import PROCESSED_DIR, ROOT
from src.report_utils import to_md

SEGMENT_COLUMNS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]
K_RANGE = range(2, 7)
RANDOM_STATE = 42

# Chosen after looking at the inertia / silhouette table (see modelling report).
CHOSEN_K = 3

# Business names by cluster number. K-Means numbers the clusters arbitrarily,
# so this is filled in by hand after reading the profile table.

SEGMENT_NAMES = {
    0: "New and light users",
    1: "Loyal frequent orderers",
    2: "Big-basket occasional customers",
}

SEGMENTER_PATH = ROOT / "models" / "segmenter.pkl"


def build_customer_table(orders):
    """One row per customer with the three columns used for clustering."""
    # these columns are the same on every order of a customer, so check that
    # before taking the first value
    spread = orders.groupby("customer_id")[SEGMENT_COLUMNS].nunique().max().max()
    assert spread == 1, "customer columns change between orders of one customer"

    customers = orders.groupby("customer_id")[SEGMENT_COLUMNS].first()
    return customers.reset_index()


def evaluate_k(scaled):
    """Inertia and silhouette score for every K in K_RANGE."""
    rows = []
    for k in K_RANGE:
        model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(scaled)
        rows.append({
            "k": k,
            "inertia": model.inertia_,
            "silhouette": silhouette_score(scaled, model.labels_),
        })
    return pd.DataFrame(rows)


def build_profile(customers, orders):
    """Per segment: customer count, mean of the three columns, order-level refund rate."""
    profile = customers.groupby("segment").agg(
        customers=("customer_id", "count"),
        orders_last_90d=("orders_last_90d", "mean"),
        avg_order_value_inr=("avg_order_value_inr", "mean"),
        customer_tenure_days=("customer_tenure_days", "mean"),
    )
    refunds = orders.groupby("segment")["refund_requested"].agg(orders="count", refund_rate_pct="mean")
    refunds["refund_rate_pct"] *= 100

    profile = profile.join(refunds)
    profile.insert(0, "segment_name",
                   [SEGMENT_NAMES.get(s, f"segment_{s}") for s in profile.index])
    return profile


def main():
    orders = pd.read_csv(PROCESSED_DIR / "orders_features.csv")
    customers = build_customer_table(orders)
    assert len(customers) == 1048, f"expected 1048 customers, got {len(customers)}"

    # The scaler sees all customers. That is a known simplification, named
    # in the data audit: segments are built on all rows by design.
    scaler = StandardScaler().fit(customers[SEGMENT_COLUMNS])
    scaled = scaler.transform(customers[SEGMENT_COLUMNS])

    selection = evaluate_k(scaled)
    print("K-Means for K = 2 to 6")
    print(to_md(selection, index=False))

    kmeans = KMeans(n_clusters=CHOSEN_K, n_init=10, random_state=RANDOM_STATE).fit(scaled)
    customers["segment"] = kmeans.labels_

    # attach the segment to every order through customer_id
    orders_model = orders.merge(customers[["customer_id", "segment"]], on="customer_id", how="left")
    assert orders_model["segment"].notna().all(), "some orders have no segment"
    assert len(orders_model) == len(orders)

    profile = build_profile(customers, orders_model)
    print(f"\nProfile for K = {CHOSEN_K}")
    print(to_md(profile))

    orders_model.to_csv(PROCESSED_DIR / "orders_model.csv", index=False)
    customers[["customer_id", "segment"]].to_csv(PROCESSED_DIR / "customer_segments.csv", index=False)
    joblib.dump({"scaler": scaler, "kmeans": kmeans, "columns": SEGMENT_COLUMNS}, SEGMENTER_PATH)

    # kept so the modelling report can be assembled from them later
    selection.to_csv(PROCESSED_DIR / "segment_selection.csv", index=False)
    profile.to_csv(PROCESSED_DIR / "segment_profile.csv")
    print("\nsaved orders_model.csv, customer_segments.csv, segmenter.pkl")


if __name__ == "__main__":
    main()