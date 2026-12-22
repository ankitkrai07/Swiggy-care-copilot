"""Load the saved models and score orders (Part B task 9).

The functions take cleaned orders (the columns of orders_clean.csv, without
refund_requested) and build the same features that were used in training.
"""

import joblib
import pandas as pd

from src.features import build_features
from src.segments import SEGMENTER_PATH
from src.data import PROCESSED_DIR
from src.train import MODELS_DIR, model_matrix

# Set from the cost table printed by python -m src.evaluate (FP = INR 15, FN = INR 120).
RISK_THRESHOLD = 0.2

SEGMENTS_PATH = PROCESSED_DIR / "customer_segments.csv"

# Loaded once and reused, so scoring many orders does not re-read files each time.
_models = {}
_segment_lookup = None


def load_model(version="v2"):
    """version is "v1" (untuned baseline) or "v2" (tuned champion)."""
    if version not in _models:
        path = MODELS_DIR / f"model_{version}.pkl"
        if not path.exists():
            raise FileNotFoundError(f"no saved model for version {version}: {path}")
        _models[version] = joblib.load(path)
    return _models[version]


def _get_segment_lookup():
    global _segment_lookup
    if _segment_lookup is None:
        table = pd.read_csv(SEGMENTS_PATH)
        _segment_lookup = table.set_index("customer_id")["segment"]
    return _segment_lookup


def _add_segment(df):
    """Look up each customer's segment. Unknown customers are placed with the saved K-Means."""
    df = df.copy()
    df["segment"] = df["customer_id"].map(_get_segment_lookup())
    unknown = df["segment"].isna()
    if unknown.any():
        saved = joblib.load(SEGMENTER_PATH)
        columns = df.loc[unknown, saved["columns"]]
        df.loc[unknown, "segment"] = saved["kmeans"].predict(
            saved["scaler"].transform(columns))
    df["segment"] = df["segment"].astype(int)
    return df


def _score(orders, model):
    """Probabilities of refund for a table of cleaned orders."""
    df = orders.copy()
    df["order_date"] = pd.to_datetime(df["order_date"])
    features = _add_segment(build_features(df))
    return model.predict_proba(model_matrix(features))[:, 1]


def predict_one(order_dict, version="v2"):
    """Refund probability for one order given as a dict of cleaned order columns."""
    orders = pd.DataFrame([order_dict])
    return float(_score(orders, load_model(version))[0])


def predict_batch(input_csv, output_csv, version="v2"):
    """Score every order in input_csv, write the result to output_csv and return it."""
    orders = pd.read_csv(input_csv)
    proba = _score(orders, load_model(version))
    result = pd.DataFrame({
        "order_id": orders["order_id"],
        "refund_probability": proba,
        "risk_flag": (proba >= RISK_THRESHOLD).astype(int),
    })
    result.to_csv(output_csv, index=False)
    return result