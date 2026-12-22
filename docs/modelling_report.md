# Modelling report

## 1. Customer segments

Produced by `python -m src.segments`. The customer table has 1048 rows (one per
customer) with orders_last_90d, avg_order_value_inr and customer_tenure_days.
The three columns were standardised and K-Means was run for K = 2 to 6
with random_state=42.

| k   | inertia  | silhouette |
| --- | -------- | ---------- |
| 2   | 1473.634 | 0.534      |
| 3   | 465.906  | 0.700      |
| 4   | 362.448  | 0.582      |
| 5   | 305.233  | 0.578      |
| 6   | 260.350  | 0.492      |

**Chosen K = 3.** The silhouette score is highest at K = 3 (0.700, against 0.534
at K = 2 and 0.582 at K = 4). Inertia drops by about 68 percent from K = 2 to
K = 3 but only by about 22 percent from K = 3 to K = 4, so the elbow is at 3.
Three groups are also easy to explain to a business team. The clustering does
not use refund_requested, so it adds no target leakage.

| segment | segment_name                    | customers | orders_last_90d | avg_order_value_inr | customer_tenure_days | orders | refund_rate_pct |
| ------- | ------------------------------- | --------- | --------------- | ------------------- | -------------------- | ------ | --------------- |
| 0       | New and light users             | 366       | 2.221           | 325.948             | 60.986               | 675    | 11.407          |
| 1       | Loyal frequent orderers         | 412       | 14.005          | 278.585             | 704.573              | 2605   | 9.904           |
| 2       | Big-basket occasional customers | 270       | 5.122           | 740.004             | 510.993              | 720    | 12.778          |

Segment 1 is the largest (2605 of 4000 orders) and has the lowest order-level
refund rate (9.904 percent). Segment 2 spends the most per order and has the
highest refund rate (12.778 percent), and segment 0 is new and orders rarely
(11.407 percent). The gaps are modest, so the segment is a helpful but weak signal.

## 2. Train and test split

`src/train.py` splits `orders_model.csv` 80/20, stratified on refund_requested,
with random_state=42. The model uses 36 features: 33 numeric or already one-hot
columns plus the segment as 3 one-hot columns (segment_0, segment_1, segment_2).
Identifiers, the order date, the raw text categoricals and distance_band are not used.

| set   | rows | no_refund | refund | refund_rate_pct |
| ----- | ---- | --------- | ------ | --------------- |
| all   | 4000 | 3573      | 427    | 10.675          |
| train | 3200 | 2858      | 342    | 10.688          |
| test  | 800  | 715       | 85     | 10.625          |

## 3. Baseline and logistic regression

A model that always predicts "no refund" gets a test accuracy of 0.8938 (715 of 800)
and a recall of 0.000. Only 10.6 percent of orders are refunds, so accuracy rewards
the majority class: this useless model scores almost 90 percent while catching
none of the 85 refunds the business wants to find.

Logistic regression uses standardised features. The scaler is inside a pipeline,
so it is fitted on the training rows only (and again inside every CV fold).
Confusion matrix on the test set at threshold 0.5:

|                  | predicted no refund | predicted refund |
| ---------------- | ------------------- | ---------------- |
| actual no refund | 713                 | 2                |
| actual refund    | 67                  | 18               |

Precision 0.900, recall 0.212, F1 0.343, ROC AUC 0.790. At 0.5 the model is very
cautious: it flags only 20 orders, 18 of them correctly, and misses 67 of the 85
refunds. Moving the threshold is handled in section 6.

## 4. Three models compared

Test metrics are at threshold 0.5 on the 800 test orders. The last column is the
mean and standard deviation of ROC AUC over 5-fold stratified CV on the training set.

| model               | precision | recall | f1    | roc_auc | cv_roc_auc    |
| ------------------- | --------- | ------ | ----- | ------- | ------------- |
| Logistic regression | 0.900     | 0.212  | 0.343 | 0.790   | 0.764 ± 0.025 |
| Random forest       | 0.941     | 0.188  | 0.314 | 0.718   | 0.738 ± 0.023 |
| XGBoost             | 0.727     | 0.188  | 0.299 | 0.711   | 0.716 ± 0.018 |

Overfitting check (train ROC AUC against CV ROC AUC):

| model               | train_roc_auc | cv_roc_auc_mean | gap   | cv_avg_precision |
| ------------------- | ------------- | --------------- | ----- | ---------------- |
| Logistic regression | 0.787         | 0.764           | 0.023 | 0.410            |
| Random forest       | 1.000         | 0.738           | 0.262 | 0.384            |
| XGBoost             | 1.000         | 0.716           | 0.284 | 0.346            |

- **Logistic regression** does not overfit: the gap is only 0.023.
- **Random forest** overfits strongly. It scores a perfect 1.000 on the training rows but 0.738 in CV, a gap of 0.262.
- **XGBoost** overfits the most, with a gap of 0.284.
- **OOB score:** the random forest's out-of-bag accuracy is 0.9031. That barely beats the 0.8931 you get by always predicting "no refund" on the training rows (2858 of 3200).
- **v1:** the untuned logistic regression has the best CV ROC AUC, so it is saved as `model_v1.pkl`. This choice used CV only, not the test set.

## 5. Tuning

Both searches use 5-fold stratified CV on the training set and score with
average precision. Only 10.7 percent of orders are refunds, and average precision
measures how well the refund class is ranked. Unlike accuracy it cannot be
inflated by predicting the majority class.

- Random forest: GridSearchCV over max*depth [4, 8, 12], min_samples_leaf [1, 5, 10]
  and max_features ["sqrt", 0.3, 0.5] = 27 combinations (135 fits).
  best_params*: max_depth 4, max_features 0.5, min_samples_leaf 10.
- XGBoost: RandomizedSearchCV with n*iter=30 (150 fits) over n_estimators, max_depth,
  learning_rate, subsample, colsample_bytree and min_child_weight.
  best_params*: subsample 1.0, n_estimators 200, min_child_weight 1, max_depth 2,
  learning_rate 0.05, colsample_bytree 0.8.

| model                        | combinations | cv_avg_precision | precision | recall | f1    | roc_auc |
| ---------------------------- | ------------ | ---------------- | --------- | ------ | ----- | ------- |
| Random forest (GridSearchCV) | 27           | 0.405            | 0.938     | 0.176  | 0.297 | 0.790   |
| XGBoost (RandomizedSearchCV) | 30           | 0.410            | 0.810     | 0.200  | 0.321 | 0.779   |

Test columns come from `best_estimator_` at threshold 0.5.

**Champion: tuned XGBoost.** It is chosen by CV score (0.4100 against 0.405), not by
test score. The tuned random forest has the higher test ROC AUC (0.790 against
0.779), but the test set is not used to pick a model, so this does not change the
choice. The CV margin is very small, so the two tuned models are close to a tie.
Tuning helped both models by making the trees much shallower: CV average precision
went from 0.384 to 0.405 for the forest and from 0.346 to 0.410 for XGBoost. The tuned
XGBoost (0.410) only matches the untuned logistic regression (0.410), which suggests
that the refund signal is weak and mostly simple. The best random forest settings sit
at the edge of the grid (lowest depth, largest leaf size), so a wider grid might do
slightly better. The champion is saved as `model_v2.pkl`.

## 6. Threshold and cost

The champion (tuned XGBoost) was scored on the 800 test orders at four thresholds.
A false positive (a needless check) costs INR 15 and a false negative (a missed
refund) costs INR 120, so total cost = 15 x FP + 120 x FN.

| threshold | tn  | fp  | fn  | tp  | precision | recall | f1    | total_cost_inr |
| --------- | --- | --- | --- | --- | --------- | ------ | ----- | -------------- |
| 0.2       | 640 | 75  | 47  | 38  | 0.336     | 0.447  | 0.384 | 6765           |
| 0.3       | 698 | 17  | 57  | 28  | 0.622     | 0.329  | 0.431 | 7095           |
| 0.4       | 709 | 6   | 61  | 24  | 0.800     | 0.282  | 0.417 | 7410           |
| 0.5       | 711 | 4   | 68  | 17  | 0.810     | 0.200  | 0.321 | 8220           |

If no order is flagged, all 85 refunds are missed and the cost is INR 10200.
The cheapest threshold is **0.2 at INR 6765**, which is INR 3435 (33.7 percent)
less than flagging nothing. `RISK_THRESHOLD = 0.2` is set in `src/predict.py`.
A missed refund costs 8 times a false alarm, so catching more refunds pays off
even with many extra false alarms. For well-calibrated probabilities the cost-optimal
cut-off is 15 / (15 + 120) = 0.111, which is below every threshold in the table,
so the lowest threshold being cheapest is expected. F1 alone would have picked 0.3
(0.431), but F1 ignores the unequal costs.

This decision was made on the test set. Limitation: the threshold was chosen on the
same data that is used to report its cost, so the INR 6765 figure is slightly
optimistic and, with only 85 refunds in the test set, it may not repeat on new data.

## 7. L1 vs L2, importances

**L1 vs L2.** Logistic regression on standardised features with the saga solver
and the same strength (alpha = 1, i.e. C = 1) for both penalties.

| penalty | solver | alpha | zero_coefficients | nonzero_coefficients | test_roc_auc |
| ------- | ------ | ----- | ----------------- | -------------------- | ------------ |
| L2      | saga   | 1.000 | 0                 | 36                   | 0.790        |
| L1      | saga   | 1.000 | 8                 | 28                   | 0.792        |

L1 sets 8 coefficients to exactly zero and removes these features:
delivery_distance_km, promised_eta_min, value_per_item,
cuisine_category_North_Indian, payment_mode_Card, payment_mode_Wallet, segment_1
and segment_2. Test ROC AUC does not suffer (0.792 against 0.790), so those 8
columns added nothing the other 28 did not already carry. Distance and promised
ETA are largely covered by delay_min and delay_ratio, which are built from them.
Only segment_0 (new and light users) survives of the three segment columns.

**Random forest.** The untuned random forest (300 trees) has an OOB score of
0.9031. Top 10 impurity importances, with permutation importance on the test set
(scoring = roc_auc, 10 repeats). The permutation numbers are the drop in test ROC AUC
when the column is shuffled. `carries_signal` is "yes" only if the mean drop is more
than twice its standard deviation.

| feature              | impurity_importance | perm_auc_drop_mean | perm_auc_drop_std | carries_signal |
| -------------------- | ------------------- | ------------------ | ----------------- | -------------- |
| delay_ratio          | 0.108               | 0.027              | 0.018             | no             |
| delay_min            | 0.103               | 0.020              | 0.019             | no             |
| actual_delivery_min  | 0.092               | 0.001              | 0.009             | no             |
| value_per_item       | 0.056               | -0.006             | 0.008             | no             |
| order_value_inr      | 0.056               | -0.010             | 0.008             | no             |
| restaurant_rating    | 0.054               | 0.005              | 0.012             | no             |
| delivery_distance_km | 0.054               | -0.012             | 0.009             | no             |
| avg_order_value_inr  | 0.054               | -0.013             | 0.005             | no             |
| customer_tenure_days | 0.053               | -0.004             | 0.004             | no             |
| promised_eta_min     | 0.047               | -0.012             | 0.009             | no             |

The three most important features by impurity are delay_ratio, delay_min and
actual_delivery_min, all about how late the order was, which fits the EDA (delivery
time has the highest correlation with refunds, 0.332) and the business logic that late
food gets refunded. Impurity importance spreads small amounts over the continuous
columns (order value, distance, tenure, each around 0.05) because a forest can split
on them many times, even where they are only noise.

Permutation importance is for reporting only and no model choice depends on it.
It shows that the continuous columns from value_per_item down to promised_eta_min
carry no signal for the forest: shuffling them leaves test AUC unchanged or slightly
higher (drops of -0.013 to 0.005). Only delay_ratio (0.027) and delay_min (0.020) have
a clearly positive mean drop, and even they fall short of the two-standard-deviation
rule, so the signal in this data is weak. actual_delivery_min has a large impurity
importance but a drop of only 0.001, because delay_min and delay_ratio contain the same
information, so the forest can recover it when one of them is shuffled. This random
forest is the untuned one that overfits, so its importances are noisier than those of
a tuned model would be.

## 8. Fairness: Metro vs Tier-2

Champion at RISK_THRESHOLD = 0.2 on the test set.

| group  | orders | actual_refunds | share_flagged_pct | recall | precision |
| ------ | ------ | -------------- | ----------------- | ------ | --------- |
| Metro  | 634    | 67             | 12.461            | 0.433  | 0.367     |
| Tier-2 | 166    | 18             | 20.482            | 0.500  | 0.265     |

|              | share_flagged_gap_pct_points | recall_gap | precision_gap |
| ------------ | ---------------------------- | ---------- | ------------- |
| absolute gap | 8.021                        | 0.067      | 0.102         |

These gaps are indicative only. Tier-2 has 166 orders and 18 refunds, so one refund
moves its recall by 0.056.

Recall is similar (0.500 against 0.433), and the gap of 0.067 is about one refund,
so the model does not miss Tier-2 refunds more often. The difference is in false
alarms: Tier-2 orders are flagged 1.6 times as often (20.5 against 12.5 percent) even
though the test refund rates are almost equal (10.8 against 10.6 percent), so
precision is lower (0.265 against 0.367). Part of the reason is probably that Tier-2
had the higher refund rate across all 4000 orders (13.1 against 10.1 percent), which
the model learned. I judge this acceptable as long as a flag only triggers a cheap
check (INR 15 per false alarm). It is not acceptable for an automatic action such as
denying a refund.

**Mitigation:** retrain without the city_tier columns, recompute the flagged-share
gap, and use the flag only for a manual check until it is confirmed on more Tier-2 data.

## 9. Versioning

`models/model_registry.md` is written by `python -m src.evaluate`.

| file         | role                  | model type                          | key hyperparameters                                                                                        | test ROC AUC | test F1 at 0.5 | test F1 at 0.2 |
| ------------ | --------------------- | ----------------------------------- | ---------------------------------------------------------------------------------------------------------- | ------------ | -------------- | -------------- |
| model_v1.pkl | best untuned baseline | StandardScaler + LogisticRegression | L2 penalty, default strength (same as C=1.0), max_iter=1000                                                | 0.790        | 0.343          | 0.389          |
| model_v2.pkl | tuned champion        | XGBClassifier                       | n_estimators=200, max_depth=2, learning_rate=0.05, subsample=1.0, colsample_bytree=0.8, min_child_weight=1 | 0.779        | 0.321          | 0.384          |

Both models were trained on `orders_model.csv` (3200 train rows, 36 features) and
saved on 2026-12-22. v1 was chosen as the untuned model with the best CV ROC AUC
and v2 as the tuned model with the best CV average precision. Neither choice used the test set.

`src/predict.py` has `load_model(version)`, `predict_one(order_dict)` and
`predict_batch(input_csv, output_csv)`. On 20 random orders the largest difference
between predict_one and predict_batch is 0.00e+00 (limit 1e-9). The difference is
exactly zero because both functions go through the same feature-building and scoring code.
