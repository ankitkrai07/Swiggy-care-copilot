"""Sends sample requests to the running API and writes docs/api_log.md (Part F).

Start the server in another window first:
    uvicorn app:app --host 127.0.0.1 --port 8000
Then run:
    python -m src.api_log
"""

import json
import time

import pandas as pd
import requests

from src.data import PROCESSED_DIR, ROOT

HOST, PORT, SCHEME = "127.0.0.1", 8000, "http"
BASE = f"{SCHEME}://{HOST}:{PORT}"  # built from parts so the repo text holds no link
LOG_PATH = ROOT / "docs" / "api_log.md"

ORDERS = pd.read_csv(PROCESSED_DIR / "orders_clean.csv")


def order_payload(order_id):
    """The cleaned order as a JSON-ready dict, without the label column."""
    row = ORDERS[ORDERS["order_id"] == order_id].drop(columns=["refund_requested"])
    return json.loads(row.to_json(orient="records"))[0]


def build_requests():
    negative_value = order_payload("ORD000266")
    negative_value["order_value_inr"] = -50
    unknown_city = order_payload("ORD000266")
    unknown_city["city"] = "Atlantis"
    # (title, method, path, body, expected status)
    return [
        ("health check", "GET", "/health", None, 200),
        ("order ORD000266, 104 minutes late", "POST", "/predict-risk", order_payload("ORD000266"), 200),
        ("order ORD000002, 8 minutes late", "POST", "/predict-risk", order_payload("ORD000002"), 200),
        ("INVALID: negative order value", "POST", "/predict-risk", negative_value, 422),
        ("INVALID: city that is not in the data", "POST", "/predict-risk", unknown_city, 422),
        ("late delivery ticket", "POST", "/triage", {"text": "my order has not arrived and it is late"}, 200),
        ("refund question", "POST", "/triage", {"text": "How long does a card refund take?"}, 200),
        ("two problems in one ticket", "POST", "/triage",
         {"text": "The biryani was cold and the raita was missing"}, 200),
        ("INVALID: blank text", "POST", "/triage", {"text": "   "}, 422),
        ("INVALID: text field missing", "POST", "/triage", {}, 422),
        ("session demo-1, turn 1", "POST", "/ask",
         {"message": "Hi, I am Aarav from Pune.", "session_id": "demo-1"}, 200),
        ("session demo-1, turn 2", "POST", "/ask",
         {"message": "My order ORD000266 was very late.", "session_id": "demo-1"}, 200),
        ("session demo-1, turn 3 (order ID comes from memory)", "POST", "/ask",
         {"message": "Will I get any compensation for it?", "session_id": "demo-1"}, 200),
        ("session demo-2, same question with no order in memory", "POST", "/ask",
         {"message": "Will I get any compensation for it?", "session_id": "demo-2"}, 200),
        ("session demo-2, malformed order ID", "POST", "/ask",
         {"message": "Where is ORD00026?", "session_id": "demo-2"}, 200),
        ("INVALID: empty message", "POST", "/ask", {"message": "", "session_id": "demo-1"}, 422),
        ("INVALID: session_id missing", "POST", "/ask", {"message": "Hello"}, 422),
    ]


HEADER = """# API log (Part F)

Start command, run from the repository root with the virtual environment active:

uvicorn app:app --host 127.0.0.1 --port 8000


The server only listens on this machine. The requests below were sent by
`python -m src.api_log` while the server was running. The models are loaded when the
server starts, so these are warm calls. The time is the full round trip measured by the
client, in milliseconds. Invalid input gets status 422 and a short list of field errors,
and the server keeps running.
"""


def main():
    session = requests.Session()
    lines = [HEADER]
    problems = 0
    for title, method, path, body, expected in build_requests():
        start = time.perf_counter()
        response = session.request(method, BASE + path, json=body, timeout=60)
        ms = (time.perf_counter() - start) * 1000
        flag = "ok" if response.status_code == expected else "MISMATCH"
        problems += flag != "ok"
        print(f"{flag:8} {response.status_code} {ms:7.1f} ms  {method} {path}  {title}")

        lines.append(f"## {method} {path}: {title}\n")
        if body is not None:
            lines.append("Request body:\n\n```json\n" + json.dumps(body, indent=2) + "\n```\n")
        lines.append(f"Response: status {response.status_code}, {ms:.1f} ms\n")
        lines.append("```json\n" + json.dumps(response.json(), indent=2) + "\n```\n")

    LOG_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nwrote {LOG_PATH}")
    print("all statuses as expected" if not problems else f"{problems} status mismatches")


if __name__ == "__main__":
    main()