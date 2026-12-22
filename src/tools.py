"""Tools the care agent can call. Every tool returns a plain dict."""

import re

import pandas as pd

from src.data import PROCESSED_DIR
from src.predict import RISK_THRESHOLD, predict_one
from src.rag import retrieve

ORDERS_PATH = PROCESSED_DIR / "orders_clean.csv"
ORDER_ID_RE = re.compile(r"ORD\d{6}")

_orders_cache = None


def _orders():
    # read the csv once and index it by order id for quick lookups
    global _orders_cache
    if _orders_cache is None:
        _orders_cache = pd.read_csv(ORDERS_PATH).set_index("order_id", drop=False)
    return _orders_cache


def is_valid_order_id(order_id):
    return isinstance(order_id, str) and ORDER_ID_RE.fullmatch(order_id) is not None


def _find_order(order_id):
    """Return (row, None) when found, or (None, error_dict) otherwise."""
    if not is_valid_order_id(order_id):
        message = f"'{order_id}' is not a valid order ID. An order ID is ORD followed by 6 digits."
        return None, {"error": message}
    orders = _orders()
    if order_id not in orders.index:
        return None, {"error": f"Order {order_id} was not found."}
    return orders.loc[order_id], None


def _delay_minutes(row):
    return int(row["actual_delivery_min"]) - int(row["promised_eta_min"])


def compensation_for(delay_min):
    """P01: 60+ minutes late gives INR 100, 30+ gives INR 50, otherwise nothing."""
    if delay_min >= 60:
        return 100
    if delay_min >= 30:
        return 50
    return 0


def get_order_details(order_id):
    row, error = _find_order(order_id)
    if error:
        return error
    return {
        "order_id": order_id,
        "city": row["city"],
        "payment_mode": row["payment_mode"],
        "promised_eta_min": int(row["promised_eta_min"]),
        "actual_delivery_min": int(row["actual_delivery_min"]),
        "delay_min": _delay_minutes(row),
        "order_value_inr": int(row["order_value_inr"]),
        "membership_level": row["membership_level"],
    }


def check_delay_compensation(order_id):
    row, error = _find_order(order_id)
    if error:
        return error
    delay = _delay_minutes(row)
    return {
        "order_id": order_id,
        "delay_min": delay,
        "compensation_inr": compensation_for(delay),
        "policy_id": "P01",
    }


def predict_refund_risk(order_id):
    row, error = _find_order(order_id)
    if error:
        return error
    # the model input is a cleaned order without the label column
    order = row.drop("refund_requested").to_dict()
    probability = float(predict_one(order))
    return {
        "order_id": order_id,
        "refund_probability": round(probability, 4),
        "risk_threshold": RISK_THRESHOLD,
        "high_risk": probability >= RISK_THRESHOLD,
    }


def search_policy(query):
    results = retrieve(query, k=3)
    return {
        "query": query,
        "results": [
            {
                "policy_id": r["policy_id"],
                "score": round(float(r["score"]), 3),
                "text": r["text"],
            }
            for r in results
        ],
    }