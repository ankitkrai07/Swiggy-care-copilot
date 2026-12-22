"""Part B tasks 2 to 5: split, baselines, model comparison and tuning.

Run with: python -m src.train
The threshold, L1, fairness and versioning steps live in src/evaluate.py.
"""

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV,
                                     StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.data import PROCESSED_DIR, ROOT
from src.report_utils import to_md
from src.segments import CHOSEN_K

RANDOM_STATE = 42
N_FOLDS = 5
# Only about 10.7 percent of orders are refunds, so tuning looks at how well the
# refund class is ranked (average precision) instead of plain accuracy.
TUNING_SCORING = "average_precision"
MODELS_DIR = ROOT / "models"

SEGMENT_COLUMNS = [f"segment_{i}" for i in range(CHOSEN_K)]

# Columns that go into the model, in a fixed order. Identifiers, dates, the raw
# text categoricals (their one-hot versions are below) and distance_band (it just
# repeats delivery_distance_km) are left out.
FEATURE_COLUMNS = [
    "order_hour", "items_count", "order_value_inr", "delivery_distance_km",
    "promised_eta_min", "actual_delivery_min", "restaurant_rating",
    "customer_age", "customer_tenure_days", "orders_last_90d",
    "avg_order_value_inr", "is_high_value_order", "order_month",
    "order_dayofweek", "is_weekend", "delay_min", "delay_ratio",
    "value_per_item", "membership_level_code",
    "city_tier_Metro", "city_tier_Tier-2",
    "cuisine_category_North_Indian", "cuisine_category_South_Indian",
    "cuisine_category_Biryani", "cuisine_category_Fast_Food",
    "cuisine_category_Desserts", "cuisine_category_Chinese",
    "payment_mode_UPI", "payment_mode_Card",
    "payment_mode_Cash_on_Delivery", "payment_mode_Wallet",
    "weather_Clear", "weather_Rain",
] + SEGMENT_COLUMNS


def model_matrix(df):
    """Turn a table with the feature columns and a segment column into model input."""
    X = df.copy()
    for i, col in enumerate(SEGMENT_COLUMNS):
        X[col] = (X["segment"] == i).astype(int)
    X["is_high_value_order"] = X["is_high_value_order"].astype(int)
    X = X[FEATURE_COLUMNS]
    assert not X.isna().any().any(), "model input has missing values"
    return X


def get_split():
    """80/20 split, stratified on refund_requested. Same split every call."""
    df = pd.read_csv(PROCESSED_DIR / "orders_model.csv")
    X = model_matrix(df)
    y = df["refund_requested"]
    return train_test_split(X, y, test_size=0.2, stratify=y,
                            random_state=RANDOM_STATE)


def get_cv():
    return StratifiedKFold(n_splits=N_FOLDS, shuffle=True,
                           random_state=RANDOM_STATE)


def evaluate(model, X, y, threshold=0.5):
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    return {
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, proba),
    }


def confusion_table(y_true, pred):
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return pd.DataFrame(
        [[int(tn), int(fp)], [int(fn), int(tp)]],
        index=["actual no refund", "actual refund"],
        columns=["predicted no refund", "predicted refund"],
    )


def class_count_table(y_train, y_test):
    rows = []
    for name, y in [("all", pd.concat([y_train, y_test])),
                    ("train", y_train), ("test", y_test)]:
        rows.append({
            "set": name,
            "rows": int(len(y)),
            "no_refund": int((y == 0).sum()),
            "refund": int((y == 1).sum()),
            "refund_rate_pct": float(100 * y.mean()),
        })
    return pd.DataFrame(rows).set_index("set")


def build_models():
    # Only the logistic regression needs scaling. The scaler sits inside the
    # pipeline so it is fitted on the training rows only (also inside each CV fold).
    return {
        "Logistic regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000,
                                         random_state=RANDOM_STATE)),
        ]),
        "Random forest": RandomForestClassifier(
            n_estimators=300, oob_score=True, random_state=RANDOM_STATE,
            n_jobs=-1),
        "XGBoost": XGBClassifier(
            n_estimators=300, learning_rate=0.1, max_depth=6,
            eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1),
    }


def tune_random_forest(X_train, y_train, cv):
    grid = {
        "max_depth": [4, 8, 12],
        "min_samples_leaf": [1, 5, 10],
        "max_features": ["sqrt", 0.3, 0.5],
    }
    search = GridSearchCV(
        RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE,
                               n_jobs=1),
        grid, scoring=TUNING_SCORING, cv=cv, n_jobs=-1)
    return search.fit(X_train, y_train)


def tune_xgboost(X_train, y_train, cv):
    space = {
        "n_estimators": [100, 200, 300, 400],
        "max_depth": [2, 3, 4, 5, 6],
        "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
        "subsample": [0.6, 0.8, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0],
        "min_child_weight": [1, 3, 5, 10],
    }
    search = RandomizedSearchCV(
        XGBClassifier(eval_metric="logloss", random_state=RANDOM_STATE,
                      n_jobs=1),
        space, n_iter=30, scoring=TUNING_SCORING, cv=cv,
        random_state=RANDOM_STATE, n_jobs=-1)
    return search.fit(X_train, y_train)


def show(title, table):
    print(f"\n{title}")
    print(to_md(table))


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    X_train, X_test, y_train, y_test = get_split()
    cv = get_cv()
    print(f"features used: {X_train.shape[1]}")
    show("Task 2: class counts", class_count_table(y_train, y_test))

    # ---- Task 3: baselines -------------------------------------------------
    dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    dummy_pred = dummy.predict(X_test)
    print("\nTask 3: always predict no refund")
    print(f"test accuracy = {accuracy_score(y_test, dummy_pred):.4f}, "
          f"recall = {recall_score(y_test, dummy_pred, zero_division=0):.3f}")

    # ---- Tasks 3 and 4: three untuned models -------------------------------
    fitted, compare_rows, overfit_rows = {}, [], []
    for name, model in build_models().items():
        cv_auc = cross_val_score(model, X_train, y_train, cv=cv,
                                 scoring="roc_auc")
        cv_ap = cross_val_score(model, X_train, y_train, cv=cv,
                                scoring="average_precision")
        model.fit(X_train, y_train)
        fitted[name] = model

        test = evaluate(model, X_test, y_test)
        train_auc = roc_auc_score(y_train, model.predict_proba(X_train)[:, 1])
        compare_rows.append({
            "model": name,
            "precision": test["precision"], "recall": test["recall"],
            "f1": test["f1"], "roc_auc": test["roc_auc"],
            "cv_roc_auc": f"{cv_auc.mean():.3f} ± {cv_auc.std():.3f}",
        })
        overfit_rows.append({
            "model": name,
            "train_roc_auc": train_auc,
            "cv_roc_auc_mean": cv_auc.mean(),
            "gap": train_auc - cv_auc.mean(),
            "cv_avg_precision": cv_ap.mean(),
            "cv_auc_mean_raw": cv_auc.mean(),
        })

    lr_pred = fitted["Logistic regression"].predict(X_test)
    show("Task 3: logistic regression confusion matrix (threshold 0.5, test)",
         confusion_table(y_test, lr_pred))

    show("Task 4: untuned models, test metrics at threshold 0.5 and 5-fold CV on train",
         pd.DataFrame(compare_rows).set_index("model"))
    overfit = pd.DataFrame(overfit_rows).set_index("model")
    show("Task 4: overfitting check (train AUC vs CV AUC)",
         overfit.drop(columns="cv_auc_mean_raw"))
    print(f"\nRandom forest OOB score (accuracy on out-of-bag rows): "
          f"{fitted['Random forest'].oob_score_:.4f}")

    # model_v1 = best untuned model by CV ROC AUC (not by test score)
    v1_name = overfit["cv_auc_mean_raw"].idxmax()
    joblib.dump(fitted[v1_name], MODELS_DIR / "model_v1.pkl")
    print(f"model_v1 = untuned {v1_name} (highest CV ROC AUC)")

    # ---- Task 5: tuning ----------------------------------------------------
    print("\nTask 5: tuning, this takes a few minutes...")
    searches = {
        "Random forest (GridSearchCV)": tune_random_forest(X_train, y_train, cv),
        "XGBoost (RandomizedSearchCV)": tune_xgboost(X_train, y_train, cv),
    }
    tuned_rows = []
    for name, search in searches.items():
        test = evaluate(search.best_estimator_, X_test, y_test)
        tuned_rows.append({
            "model": name,
            "combinations": int(len(search.cv_results_["params"])),
            "cv_avg_precision": float(search.best_score_),
            "precision": test["precision"], "recall": test["recall"],
            "f1": test["f1"], "roc_auc": test["roc_auc"],
        })
        print(f"\n{name} best_params_: {search.best_params_}")
    show(f"Task 5: tuned models (scoring = {TUNING_SCORING}, {N_FOLDS}-fold CV on train; "
         "test metrics at threshold 0.5)",
         pd.DataFrame(tuned_rows).set_index("model"))

    # champion = highest CV score, test score is not used for this choice
    champion_name = max(searches, key=lambda n: searches[n].best_score_)
    champion = searches[champion_name]
    joblib.dump(champion.best_estimator_, MODELS_DIR / "model_v2.pkl")
    print(f"\nChampion (chosen by CV score): {champion_name}, "
          f"CV {TUNING_SCORING} = {champion.best_score_:.4f}")
    print("saved models/model_v1.pkl and models/model_v2.pkl")


if __name__ == "__main__":
    main()