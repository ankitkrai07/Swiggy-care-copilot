"""Part B tasks 6 to 9: threshold costs, L1 vs L2, importances, fairness,
the model registry and the predict_one / predict_batch agreement check.

Run with: python -m src.evaluate
Needs models/model_v1.pkl and models/model_v2.pkl from python -m src.train.
"""

import tempfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data import PROCESSED_DIR
from src.predict import RISK_THRESHOLD, load_model, predict_batch, predict_one
from src.report_utils import to_md
from src.train import MODELS_DIR, RANDOM_STATE, build_models, get_split
from src.train import evaluate as score_model

COST_FP = 15     # INR lost on a false alarm (a needless check)
COST_FN = 120    # INR lost on a missed refund
THRESHOLDS = [0.2, 0.3, 0.4, 0.5]
LR_ALPHA = 1.0   # regularisation strength, alpha = 1 / C (same as the baseline model)

KEY_PARAMS = {
    "RandomForestClassifier": ["n_estimators", "max_depth", "min_samples_leaf",
                               "max_features"],
    "XGBClassifier": ["n_estimators", "max_depth", "learning_rate", "subsample",
                      "colsample_bytree", "min_child_weight"],
}


def show(title, table, index=True):
    print(f"\n{title}")
    print(to_md(table, index=index))


# ---- Task 6: thresholds and cost ------------------------------------------
def threshold_table(model, X, y):
    proba = model.predict_proba(X)[:, 1]
    rows = []
    for t in THRESHOLDS:
        pred = (proba >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
        rows.append({
            "threshold": t,
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "total_cost_inr": int(COST_FP * fp + COST_FN * fn),
        })
    return pd.DataFrame(rows).set_index("threshold")


# ---- Task 7: L1 vs L2, importances ----------------------------------------
def make_lr(penalty):
    """Logistic regression with an L1 or L2 penalty, fitted with the saga solver.

    In scikit-learn 1.10 the penalty is set through l1_ratio (1.0 = L1, 0.0 = L2)
    and the strength through alpha, which is 1 / C.
    """
    return LogisticRegression(l1_ratio=1.0 if penalty == "l1" else 0.0,
                              solver="saga", alpha=LR_ALPHA, max_iter=5000,
                              random_state=RANDOM_STATE)

def l1_vs_l2(X_train, y_train, X_test, y_test):
    rows, l1_removed = [], []
    for penalty in ["l2", "l1"]:
        model = Pipeline([("scaler", StandardScaler()),
                          ("model", make_lr(penalty))]).fit(X_train, y_train)
        lr = model.named_steps["model"]
        coefs = pd.Series(lr.coef_[0], index=X_train.columns)
        zeros = list(coefs.index[coefs == 0])
        rows.append({
            "penalty": penalty.upper(),
            "solver": lr.solver,
            "alpha": LR_ALPHA,
            "zero_coefficients": len(zeros),
            "nonzero_coefficients": int((coefs != 0).sum()),
            "test_roc_auc": roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]),
        })
        if penalty == "l1":
            l1_removed = zeros
    return pd.DataFrame(rows).set_index("penalty"), l1_removed


def rf_importance(X_train, y_train, X_test, y_test):
    rf = build_models()["Random forest"].fit(X_train, y_train)
    impurity = (pd.Series(rf.feature_importances_, index=X_train.columns)
                .sort_values(ascending=False).head(10))
    perm = permutation_importance(rf, X_test, y_test, scoring="roc_auc",
                                  n_repeats=10, random_state=RANDOM_STATE,
                                  n_jobs=-1)
    perm_mean = pd.Series(perm.importances_mean, index=X_test.columns)
    perm_std = pd.Series(perm.importances_std, index=X_test.columns)
    table = pd.DataFrame({
        "impurity_importance": impurity,
        "perm_auc_drop_mean": perm_mean[impurity.index],
        "perm_auc_drop_std": perm_std[impurity.index],
    })
    # a feature carries signal if shuffling it lowers AUC by more than 2 std
    table["carries_signal"] = np.where(
        table["perm_auc_drop_mean"] > 2 * table["perm_auc_drop_std"], "yes", "no")
    table.index.name = "feature"
    return rf.oob_score_, table


# ---- Task 8: fairness -----------------------------------------------------
def fairness_tables(model, X, y, threshold):
    proba = model.predict_proba(X)[:, 1]
    flag = (proba >= threshold).astype(int)
    y_arr = y.to_numpy()
    is_tier2 = (X["city_tier_Tier-2"] == 1).to_numpy()
    rows = []
    for name, mask in [("Metro", ~is_tier2), ("Tier-2", is_tier2)]:
        rows.append({
            "group": name,
            "orders": int(mask.sum()),
            "actual_refunds": int(y_arr[mask].sum()),
            "share_flagged_pct": 100 * float(flag[mask].mean()),
            "recall": recall_score(y_arr[mask], flag[mask], zero_division=0),
            "precision": precision_score(y_arr[mask], flag[mask], zero_division=0),
        })
    groups = pd.DataFrame(rows).set_index("group")
    gaps = pd.DataFrame([{
        "share_flagged_gap_pct_points": abs(groups.loc["Tier-2", "share_flagged_pct"]
                                            - groups.loc["Metro", "share_flagged_pct"]),
        "recall_gap": abs(groups.loc["Tier-2", "recall"] - groups.loc["Metro", "recall"]),
        "precision_gap": abs(groups.loc["Tier-2", "precision"]
                             - groups.loc["Metro", "precision"]),
    }], index=["absolute gap"])
    return groups, gaps


# ---- Task 9: registry and agreement check ---------------------------------
def describe(model):
    final = model.steps[-1][1] if isinstance(model, Pipeline) else model
    name = type(final).__name__
    params = final.get_params()
    if name == "LogisticRegression":
        # scikit-learn 1.10 reports C as "deprecated", so describe the default instead
        text = (f"L2 penalty, default strength (same as C=1.0), "
                f"max_iter={params['max_iter']}")
    else:
        text = ", ".join(f"{k}={params[k]}" for k in KEY_PARAMS[name])
    if isinstance(model, Pipeline):
        name = "StandardScaler + " + name
    return name, text


def write_registry(n_train, n_features, X_test, y_test):
    rows = []
    for version, role in [("v1", "best untuned baseline"), ("v2", "tuned champion")]:
        model = load_model(version)
        model_type, params = describe(model)
        at_half = score_model(model, X_test, y_test, 0.5)
        at_risk = score_model(model, X_test, y_test, RISK_THRESHOLD)
        rows.append({
            "file": f"model_{version}.pkl",
            "role": role,
            "training_data": f"orders_model.csv, {n_train} train rows, {n_features} features",
            "model_type": model_type,
            "key_hyperparameters": params,
            "test_roc_auc": at_half["roc_auc"],
            "test_f1_at_0.5": at_half["f1"],
            "test_f1_at_risk_threshold": at_risk["f1"],
            "date": date.today().isoformat(),
        })
    table = pd.DataFrame(rows)
    text = (
        "# Model registry\n\n"
        "Written by `python -m src.evaluate`. Test metrics are on the 20 percent "
        "hold-out (800 orders).\n"
        f"RISK_THRESHOLD in src/predict.py is {RISK_THRESHOLD}. "
        "model_v2.pkl is the model used by the app.\n\n"
        + to_md(table, index=False) + "\n"
    )
    (MODELS_DIR / "model_registry.md").write_text(text, encoding="utf-8")
    return table


def check_agreement(n=20):
    """predict_one and predict_batch must give the same probabilities."""
    orders = pd.read_csv(PROCESSED_DIR / "orders_clean.csv")
    inputs = orders.sample(n, random_state=RANDOM_STATE).drop(columns="refund_requested")
    one = np.array([predict_one(row.to_dict()) for _, row in inputs.iterrows()])
    with tempfile.TemporaryDirectory() as tmp:
        in_path = Path(tmp) / "orders_in.csv"
        inputs.to_csv(in_path, index=False)
        batch = predict_batch(in_path, Path(tmp) / "scores_out.csv")
    biggest_diff = float(np.abs(one - batch["refund_probability"].to_numpy()).max())
    assert biggest_diff < 1e-9, f"predict_one and predict_batch differ by {biggest_diff}"
    return biggest_diff


def main():
    X_train, X_test, y_train, y_test = get_split()
    champion = load_model("v2")

    # Task 6
    table = threshold_table(champion, X_test, y_test)
    show(f"Task 6: champion on the test set (cost = {COST_FP} x FP + {COST_FN} x FN, INR)",
         table)
    print(f"cost if no order is flagged: INR {COST_FN * int(y_test.sum())}")
    cheapest = table["total_cost_inr"].idxmin()
    print(f"cheapest threshold: {cheapest} "
          f"(INR {int(table.loc[cheapest, 'total_cost_inr'])})")
    if cheapest == RISK_THRESHOLD:
        print(f"RISK_THRESHOLD in src/predict.py is {RISK_THRESHOLD}: OK")
    else:
        print(f"MISMATCH: RISK_THRESHOLD in src/predict.py is {RISK_THRESHOLD}. "
              f"Change it to {cheapest} and run this script again.")

    # Task 7
    l1_l2, l1_removed = l1_vs_l2(X_train, y_train, X_test, y_test)
    show("Task 7: logistic regression, L2 vs L1 (standardised features)", l1_l2)
    print(f"features with exactly zero coefficient under L1 ({len(l1_removed)}): "
          f"{', '.join(l1_removed) if l1_removed else 'none'}")
    oob, importance = rf_importance(X_train, y_train, X_test, y_test)
    print(f"\nRandom forest OOB score: {oob:.4f}")
    show("Task 7: top 10 impurity importances with permutation importance on test "
         "(scoring = roc_auc, 10 repeats)", importance)

    # Task 8
    groups, gaps = fairness_tables(champion, X_test, y_test, RISK_THRESHOLD)
    show(f"Task 8: Metro vs Tier-2 at RISK_THRESHOLD = {RISK_THRESHOLD}", groups)
    show("Task 8: absolute gaps", gaps)

    # Task 9
    registry = write_registry(len(X_train), X_train.shape[1], X_test, y_test)
    show("Task 9: models/model_registry.md", registry, index=False)
    diff = check_agreement(20)
    print(f"\npredict_one vs predict_batch on 20 orders: largest difference = {diff:.2e} (limit 1e-9)")


if __name__ == "__main__":
    main()