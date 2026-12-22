# Data audit

Written by `python -m src.audit_report`. Every number below comes from that run.

Environment: Python 3.12.10, NumPy 2.5.5, pandas 3.1.2.

## 1. Raw orders file (`data/raw/orders.csv`)

Shape: 4080 rows x 21 columns.

### Column types

|  | dtype |
|---|---|
| order_id | str |
| customer_id | str |
| order_date | str |
| order_hour | int64 |
| city | str |
| city_tier | str |
| cuisine_category | str |
| membership_level | str |
| payment_mode | str |
| weather | str |
| items_count | int64 |
| order_value_inr | int64 |
| delivery_distance_km | float64 |
| promised_eta_min | int64 |
| actual_delivery_min | int64 |
| restaurant_rating | float64 |
| customer_age | float64 |
| customer_tenure_days | int64 |
| orders_last_90d | int64 |
| avg_order_value_inr | int64 |
| refund_requested | int64 |

### Missing values per column

|  | missing_values |
|---|---|
| order_id | 0 |
| customer_id | 0 |
| order_date | 0 |
| order_hour | 0 |
| city | 0 |
| city_tier | 0 |
| cuisine_category | 0 |
| membership_level | 0 |
| payment_mode | 0 |
| weather | 0 |
| items_count | 0 |
| order_value_inr | 0 |
| delivery_distance_km | 0 |
| promised_eta_min | 0 |
| actual_delivery_min | 0 |
| restaurant_rating | 169 |
| customer_age | 195 |
| customer_tenure_days | 0 |
| orders_last_90d | 0 |
| avg_order_value_inr | 0 |
| refund_requested | 0 |

Only restaurant_rating and customer_age have gaps; every other column is complete.
After the duplicates are removed the gaps are
restaurant_rating = 165 and
customer_age = 189.
### Duplicates

Fully duplicated rows: 80. That leaves 4000 unique orders.

### Numeric summary

|  | count | mean | std | min | 25% | 50% | 75% | max |
|---|---|---|---|---|---|---|---|---|
| order_hour | 4080.000 | 17.283 | 3.780 | 10.000 | 14.000 | 18.000 | 20.000 | 23.000 |
| items_count | 4080.000 | 3.589 | 1.584 | 1.000 | 2.000 | 3.000 | 5.000 | 9.000 |
| order_value_inr | 4080.000 | 397.344 | 370.400 | 95.000 | 244.750 | 312.000 | 430.000 | 8874.000 |
| delivery_distance_km | 4080.000 | 4.132 | 2.369 | 0.400 | 2.400 | 3.700 | 5.400 | 14.000 |
| promised_eta_min | 4080.000 | 36.512 | 9.917 | 15.000 | 29.000 | 35.000 | 42.000 | 80.000 |
| actual_delivery_min | 4080.000 | 50.958 | 18.840 | 13.000 | 39.000 | 49.000 | 59.000 | 290.000 |
| restaurant_rating | 3911.000 | 4.084 | 0.492 | 2.500 | 3.700 | 4.100 | 4.400 | 5.000 |
| customer_age | 3885.000 | 40.798 | 13.889 | 18.000 | 28.000 | 41.000 | 53.000 | 65.000 |
| customer_tenure_days | 4080.000 | 557.574 | 293.422 | 3.000 | 417.750 | 588.000 | 755.000 | 1309.000 |
| orders_last_90d | 4080.000 | 10.913 | 5.775 | 1.000 | 5.000 | 13.000 | 15.000 | 22.000 |
| avg_order_value_inr | 4080.000 | 370.720 | 184.174 | 156.000 | 262.000 | 298.500 | 355.000 | 963.000 |
| refund_requested | 4080.000 | 0.107 | 0.309 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |

### One thing that does not follow the policy handbook

1 Cash on Delivery order(s) have a value above INR 2000, which policy P06 does not allow.
The data is synthetic and does not enforce the handbook. I left these rows in because
they are rows of the dataset, not errors in how it was loaded.

## 2. Cleaning decisions (`clean_orders`)

**Duplicates.** The 80 exact duplicate rows are removed and the first copy is kept.
The same order counted twice would give the model double weight and could put a copy of one
order into both train and test.

**Dates.** `order_date` is text in DD-MM-YYYY form. It is parsed with the explicit format
`%d-%m-%Y`. Without a format, pandas can read 05-03-2026 as 3 May instead of 5 March.

**restaurant_rating (missing: 165).** Filled with the median, which is 4.1.
Ratings are capped between 2.5 and 5.0 and bunch up around 4, so the median is a value a
restaurant could really have and a few low ratings do not pull it.

**customer_age (missing: 189).** Filled with the median, which is 41.0.
Ages are spread fairly evenly between 18 and 65, so the median sits close to the mean and
filling with it does not change the shape of the column. About 5 percent of ages are missing,
so the effect on later results is small.

**High value orders.** The IQR fences for `order_value_inr` are INR -31.0 (lower) and
INR 705.0 (upper). 410 orders are above the upper fence and get
`is_high_value_order = True`. Only 8 orders are at or above INR 4,500, which is where
the injected extreme values sit. The rest are ordinary orders from customers who usually spend more.
Deleting the flagged rows would be wrong here: it would remove about 10.2 percent of the data,
mostly real big spenders, and the model would never see them. They are flagged so that
the model and the analysts can still use or ignore them.

**Result.** The cleaned table has 4000 rows, 0 missing values and
all order_id values unique. Saved to `data/processed/orders_clean.csv`.

## 3. Feature engineering decisions (`build_features`)

**distance_band.** Edges in km: [0, 2, 4, 6, 9, 15], with labels ['under_2km', '2_to_4km', '4_to_6km', '6_to_9km', '9km_plus'].
The raw distance runs from 0.4 to 14.0 km, so every row falls in a band
(missing values in `distance_band`: 0). The first bin includes its left edge.

**membership_level_code.** Mapping used: {'Basic': 0, 'Silver': 1, 'Gold': 2}.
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

The feature table has 4000 rows and 44 columns.
