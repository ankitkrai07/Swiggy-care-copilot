"""Timing for predict_one and predict_batch (Part F).

Run with:  python -m src.benchmark
Adds a Timing section to docs/api_log.md, so run src.api_log first.
"""

import tempfile
import time
from pathlib import Path

import pandas as pd

from src.data import PROCESSED_DIR, ROOT
from src.predict import load_model, predict_batch, predict_one

ORDERS_PATH = PROCESSED_DIR / "orders_clean.csv"
LOG_PATH = ROOT / "docs" / "api_log.md"
N_CALLS = 100


def main():
    orders = pd.read_csv(ORDERS_PATH).drop(columns=["refund_requested"])
    rows = orders.head(N_CALLS).to_dict("records")

    load_model()          # loading the model is not part of the timing
    predict_one(rows[0])  # one warm-up call

    start = time.perf_counter()
    for row in rows:
        predict_one(row)
    one_total_ms = (time.perf_counter() - start) * 1000
    one_avg_ms = one_total_ms / N_CALLS

    with tempfile.TemporaryDirectory() as folder:
        input_path = Path(folder) / "orders_in.csv"
        output_path = Path(folder) / "scores.csv"
        orders.to_csv(input_path, index=False)
        start = time.perf_counter()
        scores = predict_batch(input_path, output_path)
        batch_total_ms = (time.perf_counter() - start) * 1000
    n_orders = len(scores)
    batch_per_order = batch_total_ms / n_orders
    loop_estimate_ms = one_avg_ms * n_orders
    ratio = one_avg_ms / batch_per_order

    section = f"""## Timing

Measured on this machine (CPU only) with the model already loaded. One run of
`python -m src.benchmark`, so the numbers vary a little from run to run.

| method | orders scored | total time (ms) | time per order (ms) |
|---|---|---|---|
| predict_one, average of {N_CALLS} calls | {N_CALLS} | {one_total_ms:.1f} | {one_avg_ms:.3f} |
| predict_one in a loop over all {n_orders:,} orders (estimate: average x {n_orders:,}) | {n_orders:,} | {loop_estimate_ms:.1f} | {one_avg_ms:.3f} |
| predict_batch, one call on all {n_orders:,} orders | {n_orders:,} | {batch_total_ms:.1f} | {batch_per_order:.3f} |

Which one to use:

- predict_one took {one_avg_ms:.2f} ms per order and predict_batch took {batch_per_order:.3f} ms per order, so the batch is about {ratio:.0f} times cheaper per order. Probably the features, the segment lookup and the model run once on a whole table instead of {n_orders:,} times on a single row.
- A nightly job should use predict_batch. It scores {n_orders:,} orders in {batch_total_ms / 1000:.2f} s, nobody is waiting for the result, and the output is a file of probabilities and flags for the next day.
- Live chat should use predict_one. The customer is waiting on one order, {one_avg_ms:.2f} ms is small next to the rest of the reply, and waiting to collect a batch would only add delay.
- These timings are for the model alone on one laptop. A request to the API also pays for JSON handling and, for /ask, the embedding model, so see the request times above for those.
"""
    if batch_per_order >= one_avg_ms:
        print("batch was not faster per order, so the text above would be wrong.")
        print(section)
        return

    text = LOG_PATH.read_text(encoding="utf-8") if LOG_PATH.exists() else "# API log (Part F)\n"
    text = text.split("\n## Timing")[0].rstrip() + "\n\n" + section
    LOG_PATH.write_text(text, encoding="utf-8")
    print(section)
    print(f"added the Timing section to {LOG_PATH}")


if __name__ == "__main__":
    main()