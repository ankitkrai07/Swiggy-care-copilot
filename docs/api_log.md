# API log (Part F)

Start command, run from the repository root with the virtual environment active:

uvicorn app:app --host 127.0.0.1 --port 8000


The server only listens on this machine. The requests below were sent by
`python -m src.api_log` while the server was running. The models are loaded when the
server starts, so these are warm calls. The time is the full round trip measured by the
client, in milliseconds. Invalid input gets status 422 and a short list of field errors,
and the server keeps running.

## GET /health: health check

Response: status 200, 128.6 ms

```json
{
  "status": "ok",
  "model_version": "v2"
}
```

## POST /predict-risk: order ORD000266, 104 minutes late

Request body:

```json
{
  "order_id": "ORD000266",
  "customer_id": "C0861",
  "order_date": "2026-05-08",
  "order_hour": 22,
  "city": "Bengaluru",
  "city_tier": "Metro",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 2,
  "order_value_inr": 406,
  "delivery_distance_km": 2.5,
  "promised_eta_min": 30,
  "actual_delivery_min": 134,
  "restaurant_rating": 3.7,
  "customer_age": 35.0,
  "customer_tenure_days": 899,
  "orders_last_90d": 15,
  "avg_order_value_inr": 338,
  "is_high_value_order": false
}
```

Response: status 200, 95.1 ms

```json
{
  "order_id": "ORD000266",
  "refund_probability": 0.8471,
  "risk_threshold": 0.2,
  "high_risk": true,
  "model_version": "v2"
}
```

## POST /predict-risk: order ORD000002, 8 minutes late

Request body:

```json
{
  "order_id": "ORD000002",
  "customer_id": "C0973",
  "order_date": "2026-06-02",
  "order_hour": 16,
  "city": "Hyderabad",
  "city_tier": "Metro",
  "cuisine_category": "Fast Food",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Rain",
  "items_count": 6,
  "order_value_inr": 688,
  "delivery_distance_km": 3.5,
  "promised_eta_min": 29,
  "actual_delivery_min": 37,
  "restaurant_rating": 3.2,
  "customer_age": 26.0,
  "customer_tenure_days": 347,
  "orders_last_90d": 8,
  "avg_order_value_inr": 811,
  "is_high_value_order": false
}
```

Response: status 200, 15.8 ms

```json
{
  "order_id": "ORD000002",
  "refund_probability": 0.0847,
  "risk_threshold": 0.2,
  "high_risk": false,
  "model_version": "v2"
}
```

## POST /predict-risk: INVALID: negative order value

Request body:

```json
{
  "order_id": "ORD000266",
  "customer_id": "C0861",
  "order_date": "2026-05-08",
  "order_hour": 22,
  "city": "Bengaluru",
  "city_tier": "Metro",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 2,
  "order_value_inr": -50,
  "delivery_distance_km": 2.5,
  "promised_eta_min": 30,
  "actual_delivery_min": 134,
  "restaurant_rating": 3.7,
  "customer_age": 35.0,
  "customer_tenure_days": 899,
  "orders_last_90d": 15,
  "avg_order_value_inr": 338,
  "is_high_value_order": false
}
```

Response: status 422, 3.9 ms

```json
{
  "detail": [
    {
      "field": "order_value_inr",
      "message": "Input should be greater than 0"
    }
  ]
}
```

## POST /predict-risk: INVALID: city that is not in the data

Request body:

```json
{
  "order_id": "ORD000266",
  "customer_id": "C0861",
  "order_date": "2026-05-08",
  "order_hour": 22,
  "city": "Atlantis",
  "city_tier": "Metro",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 2,
  "order_value_inr": 406,
  "delivery_distance_km": 2.5,
  "promised_eta_min": 30,
  "actual_delivery_min": 134,
  "restaurant_rating": 3.7,
  "customer_age": 35.0,
  "customer_tenure_days": 899,
  "orders_last_90d": 15,
  "avg_order_value_inr": 338,
  "is_high_value_order": false
}
```

Response: status 422, 4.9 ms

```json
{
  "detail": [
    {
      "field": "city",
      "message": "unknown value 'Atlantis', expected one of ['Bengaluru', 'Chennai', 'Coimbatore', 'Delhi', 'Hyderabad', 'Indore', 'Jaipur', 'Lucknow', 'Mumbai', 'Pune']"
    }
  ]
}
```

## POST /triage: late delivery ticket

Request body:

```json
{
  "text": "my order has not arrived and it is late"
}
```

Response: status 200, 70.4 ms

```json
{
  "category": "late_delivery",
  "confidence": 0.9992
}
```

## POST /triage: refund question

Request body:

```json
{
  "text": "How long does a card refund take?"
}
```

Response: status 200, 40.4 ms

```json
{
  "category": "refund_status",
  "confidence": 0.9896
}
```

## POST /triage: two problems in one ticket

Request body:

```json
{
  "text": "The biryani was cold and the raita was missing"
}
```

Response: status 200, 56.8 ms

```json
{
  "category": "food_quality",
  "confidence": 0.9913
}
```

## POST /triage: INVALID: blank text

Request body:

```json
{
  "text": "   "
}
```

Response: status 422, 3.8 ms

```json
{
  "detail": [
    {
      "field": "text",
      "message": "Value error, text must not be blank"
    }
  ]
}
```

## POST /triage: INVALID: text field missing

Request body:

```json
{}
```

Response: status 422, 3.1 ms

```json
{
  "detail": [
    {
      "field": "text",
      "message": "Field required"
    }
  ]
}
```

## POST /ask: session demo-1, turn 1

Request body:

```json
{
  "message": "Hi, I am Aarav from Pune.",
  "session_id": "demo-1"
}
```

Response: status 200, 99.9 ms

```json
{
  "session_id": "demo-1",
  "answer": "Hello Aarav! I have noted that you are from Pune. How can I help you today? [MEMORY]",
  "trace": [
    {
      "thought": "Rule 7: the customer is introducing themselves, so I greet them.",
      "action": "respond",
      "action_input": "1 context chunks",
      "observation": "Hello Aarav! I have noted that you are from Pune. How can I help you today? [MEMORY]"
    }
  ]
}
```

## POST /ask: session demo-1, turn 2

Request body:

```json
{
  "message": "My order ORD000266 was very late.",
  "session_id": "demo-1"
}
```

Response: status 200, 82.0 ms

```json
{
  "session_id": "demo-1",
  "answer": "Order ORD000266 was promised in 30 minutes and arrived in 134 minutes. It was 104 minutes late, so under policy P01 you get compensation of INR 100. [P01]",
  "trace": [
    {
      "thought": "Rule 3: the message has the order ID ORD000266, so I look up the order and check the delay compensation.",
      "action": "get_order_details",
      "action_input": "ORD000266",
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "delay_min": 104,
        "order_value_inr": 406,
        "membership_level": "Gold"
      }
    },
    {
      "thought": "The order exists, so I check the P01 delay compensation.",
      "action": "check_delay_compensation",
      "action_input": "ORD000266",
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01"
      }
    },
    {
      "thought": "I have what I need, so I answer from the first context chunk.",
      "action": "respond",
      "action_input": "1 context chunks",
      "observation": "Order ORD000266 was promised in 30 minutes and arrived in 134 minutes. It was 104 minutes late, so under policy P01 you get compensation of INR 100. [P01]"
    }
  ]
}
```

## POST /ask: session demo-1, turn 3 (order ID comes from memory)

Request body:

```json
{
  "message": "Will I get any compensation for it?",
  "session_id": "demo-1"
}
```

Response: status 200, 52.9 ms

```json
{
  "session_id": "demo-1",
  "answer": "Order ORD000266 was promised in 30 minutes and arrived in 134 minutes. It was 104 minutes late, so under policy P01 you get compensation of INR 100. [P01]",
  "trace": [
    {
      "thought": "Rule 6: the message is about lateness or compensation and memory holds order ORD000266, so I use that order.",
      "action": "get_order_details",
      "action_input": "ORD000266",
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "delay_min": 104,
        "order_value_inr": 406,
        "membership_level": "Gold"
      }
    },
    {
      "thought": "The order exists, so I check the P01 delay compensation.",
      "action": "check_delay_compensation",
      "action_input": "ORD000266",
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01"
      }
    },
    {
      "thought": "I have what I need, so I answer from the first context chunk.",
      "action": "respond",
      "action_input": "1 context chunks",
      "observation": "Order ORD000266 was promised in 30 minutes and arrived in 134 minutes. It was 104 minutes late, so under policy P01 you get compensation of INR 100. [P01]"
    }
  ]
}
```

## POST /ask: session demo-2, same question with no order in memory

Request body:

```json
{
  "message": "Will I get any compensation for it?",
  "session_id": "demo-2"
}
```

Response: status 200, 31.1 ms

```json
{
  "session_id": "demo-2",
  "answer": "Please share your order ID (ORD followed by 6 digits) so I can check the delay.",
  "trace": [
    {
      "thought": "Rule 6: the message is about lateness but there is no order ID in the message or in memory, so I ask for it.",
      "action": "refuse",
      "action_input": "0 context chunks",
      "observation": "Please share your order ID (ORD followed by 6 digits) so I can check the delay."
    }
  ]
}
```

## POST /ask: session demo-2, malformed order ID

Request body:

```json
{
  "message": "Where is ORD00026?",
  "session_id": "demo-2"
}
```

Response: status 200, 53.7 ms

```json
{
  "session_id": "demo-2",
  "answer": "Sorry, ORD00026 does not look like a valid order ID. An order ID is ORD followed by 6 digits, for example ORD000123. Please check it and send it again.",
  "trace": [
    {
      "thought": "Rule 2: ORD00026 is not ORD plus 6 digits, so I will not look anything up.",
      "action": "refuse",
      "action_input": "0 context chunks",
      "observation": "Sorry, ORD00026 does not look like a valid order ID. An order ID is ORD followed by 6 digits, for example ORD000123. Please check it and send it again."
    }
  ]
}
```

## POST /ask: INVALID: empty message

Request body:

```json
{
  "message": "",
  "session_id": "demo-1"
}
```

Response: status 422, 3.1 ms

```json
{
  "detail": [
    {
      "field": "message",
      "message": "String should have at least 1 character"
    }
  ]
}
```

## POST /ask: INVALID: session_id missing

Request body:

```json
{
  "message": "Hello"
}
```

Response: status 422, 2.0 ms

```json
{
  "detail": [
    {
      "field": "session_id",
      "message": "Field required"
    }
  ]
}
```

## Timing

Measured on this machine (CPU only) with the model already loaded. One run of
`python -m src.benchmark`, so the numbers vary a little from run to run.

| method | orders scored | total time (ms) | time per order (ms) |
|---|---|---|---|
| predict_one, average of 100 calls | 100 | 805.9 | 8.059 |
| predict_one in a loop over all 4,000 orders (estimate: average x 4,000) | 4,000 | 32235.2 | 8.059 |
| predict_batch, one call on all 4,000 orders | 4,000 | 46.2 | 0.012 |

Which one to use:

- predict_one took 8.06 ms per order and predict_batch took 0.012 ms per order, so the batch is about 697 times cheaper per order. Probably the features, the segment lookup and the model run once on a whole table instead of 4,000 times on a single row.
- A nightly job should use predict_batch. It scores 4,000 orders in 0.05 s, nobody is waiting for the result, and the output is a file of probabilities and flags for the next day.
- Live chat should use predict_one. The customer is waiting on one order, 8.06 ms is small next to the rest of the reply, and waiting to collect a batch would only add delay.
- These timings are for the model alone on one laptop. A request to the API also pays for JSON handling and, for /ask, the embedding model, so see the request times above for those.
