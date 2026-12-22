# Model registry

Written by `python -m src.evaluate`. Test metrics are on the 20 percent hold-out (800 orders).
RISK_THRESHOLD in src/predict.py is 0.2. model_v2.pkl is the model used by the app.

| file | role | training_data | model_type | key_hyperparameters | test_roc_auc | test_f1_at_0.5 | test_f1_at_risk_threshold | date |
|---|---|---|---|---|---|---|---|---|
| model_v1.pkl | best untuned baseline | orders_model.csv, 3200 train rows, 36 features | StandardScaler + LogisticRegression | L2 penalty, default strength (same as C=1.0), max_iter=1000 | 0.790 | 0.343 | 0.389 | 2026-12-22 |
| model_v2.pkl | tuned champion | orders_model.csv, 3200 train rows, 36 features | XGBClassifier | n_estimators=200, max_depth=2, learning_rate=0.05, subsample=1.0, colsample_bytree=0.8, min_child_weight=1 | 0.779 | 0.321 | 0.384 | 2026-12-22 |
