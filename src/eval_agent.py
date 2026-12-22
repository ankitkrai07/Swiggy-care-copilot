"""Runs the 12-turn session and the 8 scenarios for Part E.
Run with: python -m src.eval_agent
"""

from src.agent import run_agent
from src.memory import MAX_CONTEXT_TOKENS, Memory

SESSION = [
    "Hi, I am Aarav from Pune.",
    "My order ORD000266 was very late.",
    "Will I get any compensation for it?",
    "Also what is the refund timeline for UPI?",
    "Can I use two promo codes next time?",
    "How do I change my registered mobile number?",
    "Do Gold members get free delivery?",
    "The app freezes on the cart page.",
    "What is the cancellation fee after the restaurant accepts?",
    "Is Cash on Delivery allowed for a 2500 rupee order?",
    "Remind me which order I complained about and what is my name?",
    "What did I ask earlier about changing my number?",
]

BOTH_ORDER_TOOLS = ["get_order_details", "check_delay_compensation"]

SCENARIOS = [
    {"id": 1, "message": "My order ORD000266 was very late.", "tools": BOTH_ORDER_TOOLS, "delay": 104, "amount": 100},
    {"id": 2, "message": "My order ORD000047 was late.", "tools": BOTH_ORDER_TOOLS, "delay": 58, "amount": 50},
    {"id": 3, "message": "My order ORD000009 was late.", "tools": BOTH_ORDER_TOOLS, "delay": 30, "amount": 50},
    {"id": 4, "message": "My order ORD000001 was late.", "tools": BOTH_ORDER_TOOLS, "delay": 29, "amount": 0},
    {"id": 5, "message": "My order ORD000002 was late.", "tools": BOTH_ORDER_TOOLS, "delay": 8, "amount": 0},
    {"id": 6, "message": "ORD999999 never reached me", "tools": ["get_order_details"], "refusal": True},
    {"id": 7, "message": "Where is ORD00026?", "tools": [], "refusal": True},
    {"id": 8, "message": "How long does a card refund take?", "tools": ["search_policy"], "cites": "P02"},
]


def short(observation):
    """Compact view of a tool result for printing."""
    if isinstance(observation, dict) and "results" in observation:
        return [(r["policy_id"], r["score"]) for r in observation["results"]]
    return str(observation)[:150]


def status(ok):
    return "PASS" if ok else "FAIL"


def run_session():
    session = Memory()
    results = []
    print("=== 12-turn session ===")
    for number, message in enumerate(SESSION, start=1):
        result = run_agent(message, session)
        results.append(result)
        recalled = ", ".join(f"turn {r['turn']} ({r['score']})" for r in result["recalled"]) or "none"
        print(f"\nTurn {number}")
        print(f"  user: {message}")
        print(f"  answer: {result['answer']}")
        print(f"  tools called: {', '.join(result['tools_called']) or 'none'}")
        print(
            f"  buffer view in prompt: {result['memory_tokens']} tokens, "
            f"{result['dropped_turns']} stored turns left out"
        )
        print(f"  recalled: {recalled}")

    print("\nAcceptance checks")
    t3, t11, t12 = results[2], results[10], results[11]
    ok = "104" in t3["answer"] and "INR 100" in t3["answer"] and "ORD000266" in str(t3["trace"][0]["action_input"])
    print(f"  turn 3 gives delay 104 and INR 100 from the remembered order: {status(ok)}")

    seen = [turn["text"] for turn in t11["history_used"]]
    ok = (
        "ORD000266" in t11["answer"]
        and "Aarav" in SESSION[0] and "Aarav" in t11["answer"]
        and t11["dropped_turns"] > 0
        and SESSION[0] not in seen
    )
    print(f"  turn 11 names ORD000266 and Aarav while older turns are dropped: {status(ok)}")

    top = t12["recalled"][0] if t12["recalled"] else {}
    ok = top.get("turn") == 6 and "turn 6" in t12["answer"] and str(top.get("score")) in t12["answer"]
    print(f"  turn 12 recalls turn 6 and shows its similarity: {status(ok)}")

    biggest = max(r["memory_tokens"] for r in results)
    print(f"  largest buffer view {biggest} tokens (limit {MAX_CONTEXT_TOKENS}): {status(biggest <= MAX_CONTEXT_TOKENS)}")
    print(f"\nFinal key facts: {session.facts}")
    print("\nPrompt built at turn 11:\n")
    print(t11["prompt"])


def run_scenarios():
    print("\n=== 8 scenarios (fresh session each) ===")
    for sc in SCENARIOS:
        result = run_agent(sc["message"], Memory())
        print(f"\nScenario {sc['id']}: {sc['message']}")
        for step in result["trace"]:
            print(f"  step: {step['action']}({str(step['action_input'])[:40]}) -> {short(step['observation'])}")
        print(f"  tools called: {', '.join(result['tools_called']) or 'none'}")
        print(f"  answer: {result['answer']}")

        ok = result["tools_called"] == sc["tools"]
        if "delay" in sc:
            check = next(s["observation"] for s in result["trace"] if s["action"] == "check_delay_compensation")
            ok = ok and check["delay_min"] == sc["delay"] and check["compensation_inr"] == sc["amount"]
            ok = ok and result["answer"].endswith("[P01]")
        if sc.get("refusal"):
            ok = ok and result["answer"].startswith("Sorry")
        if "cites" in sc:
            ok = ok and result["answer"].endswith(f"[{sc['cites']}]")
        print(f"  result: {status(ok)}")


if __name__ == "__main__":
    run_session()
    run_scenarios()