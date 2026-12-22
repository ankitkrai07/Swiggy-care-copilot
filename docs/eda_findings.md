# EDA findings

Written by `python -m src.eda`. The numbers come from `data/processed/orders_clean.csv`
(4000 unique orders, missing ratings and ages filled with the median).
Overall refund rate: 10.675 percent.

## (a) Five-number summary

|  | min | q1 | median | q3 | max |
|---|---|---|---|---|---|
| order_value_inr | 95.000 | 245.000 | 311.000 | 429.000 | 8874.000 |
| delivery_distance_km | 0.400 | 2.400 | 3.700 | 5.400 | 14.000 |
| actual_delivery_min | 13.000 | 39.000 | 49.000 | 59.000 | 290.000 |
| restaurant_rating | 2.500 | 3.800 | 4.100 | 4.400 | 5.000 |

Skewness of the four columns:

|  | skewness |
|---|---|
| order_value_inr | 12.594 |
| delivery_distance_km | 1.065 |
| actual_delivery_min | 2.599 |
| restaurant_rating | -0.144 |

Most skewed: **order_value_inr** (skewness 12.594). Reason: a few very large orders (including the injected INR 4,500 to 9,000 ones) stretch the right tail while most orders are small.

## (b) Outliers by the 1.5 x IQR rule

Lower fence = Q1 - 1.5*IQR, upper fence = Q3 + 1.5*IQR.

| column | lower_fence | upper_fence | below_lower | above_upper | total_outliers |
|---|---|---|---|---|---|
| order_value_inr | -31.000 | 705.000 | 0 | 410 | 410 |
| delivery_distance_km | -2.100 | 9.900 | 0 | 105 | 105 |
| actual_delivery_min | 9.000 | 89.000 | 0 | 105 | 105 |
| restaurant_rating | 2.900 | 5.300 | 23 | 0 | 23 |

## (c) Correlation of numeric columns with refund_requested

Sorted by absolute value. `is_high_value_order` is counted as 0/1.

|  | correlation_with_refund |
|---|---|
| actual_delivery_min | 0.332 |
| restaurant_rating | -0.120 |
| order_hour | 0.078 |
| items_count | 0.050 |
| avg_order_value_inr | 0.037 |
| orders_last_90d | -0.036 |
| is_high_value_order | 0.022 |
| customer_tenure_days | -0.018 |
| delivery_distance_km | 0.016 |
| promised_eta_min | 0.014 |
| customer_age | -0.007 |
| order_value_inr | 0.003 |

## (d) Refund rate by group

**By city_tier**

| city_tier | orders | refund_rate_pct |
|---|---|---|
| Metro | 3183 | 10.053 |
| Tier-2 | 817 | 13.097 |

**By payment_mode**

| payment_mode | orders | refund_rate_pct |
|---|---|---|
| Card | 743 | 10.767 |
| Cash on Delivery | 694 | 12.104 |
| UPI | 2157 | 10.060 |
| Wallet | 406 | 11.330 |

**By weather**

| weather | orders | refund_rate_pct |
|---|---|---|
| Clear | 3230 | 9.721 |
| Rain | 770 | 14.675 |
