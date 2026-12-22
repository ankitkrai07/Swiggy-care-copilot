"""The care agent: perceive, reason, act, observe (Part E)."""

import re

from src.llm import MIN_SCORE, build_prompt, mock_llm
from src.memory import Memory
from src.rag import section_body
from src.text import classify_ticket
from src.tools import (
    check_delay_compensation,
    get_order_details,
    is_valid_order_id,
    search_policy,
)

ORDER_TOKEN_RE = re.compile(r"\bORD\d+\b", re.IGNORECASE)
LATE_RE = re.compile(r"\blate\b|\bdelay|\bcompensat", re.IGNORECASE)
FACTS_RE = re.compile(r"\bmy name\b|\bwhich order\b|\bremind me\b", re.IGNORECASE)
RECALL_RE = re.compile(
    r"\bwhat did i (?:ask|say|tell)\b|\bdid i (?:ask|say|mention)\b|\bearlier\b|\bpreviously\b",
    re.IGNORECASE,
)

TOOL_NAMES = {
    "get_order_details",
    "check_delay_compensation",
    "predict_refund_risk",
    "search_policy",
}


def _add_step(trace, thought, action, action_input, observation):
    trace.append(
        {
            "thought": thought,
            "action": action,
            "action_input": action_input,
            "observation": observation,
        }
    )


def _delay_text(details, compensation):
    """One short paragraph the mock LLM can quote as the first context chunk."""
    trip = (
        f"Order {details['order_id']} was promised in {details['promised_eta_min']} minutes "
        f"and arrived in {details['actual_delivery_min']} minutes."
    )
    delay = compensation["delay_min"]
    amount = compensation["compensation_inr"]
    if delay <= 0:
        return f"{trip} It was not late, so no compensation applies under policy P01."
    if amount > 0:
        return (
            f"{trip} It was {delay} minutes late, so under policy P01 "
            f"you get compensation of INR {amount}."
        )
    return (
        f"{trip} It was {delay} minutes late. Policy P01 pays compensation only from "
        f"30 minutes late, so the compensation is INR 0."
    )


def _order_lookup(order_id, reason, trace):
    """Call the two order tools. Returns (context chunks, refusal text or None)."""
    details = get_order_details(order_id)
    _add_step(trace, reason, "get_order_details", order_id, details)
    if "error" in details:
        refusal = f"Sorry, I could not find order {order_id}. Please check the order ID and try again."
        return [], refusal
    compensation = check_delay_compensation(order_id)
    _add_step(
        trace,
        "The order exists, so I check the P01 delay compensation.",
        "check_delay_compensation",
        order_id,
        compensation,
    )
    chunk = {"tag": compensation["policy_id"], "text": _delay_text(details, compensation)}
    return [chunk], None


def _facts_answer(session):
    name = session.facts.get("name", "")
    order = session.facts.get("last_order_id", "")
    pieces = []
    if name:
        pieces.append(f"your name is {name}")
    if order:
        pieces.append(f"the last order you mentioned is {order}")
    if not pieces:
        return "I do not have those details from this conversation yet."
    return "From what you told me, " + " and ".join(pieces) + "."


def _recall_answer(recalled):
    if not recalled:
        return "I do not have an earlier question to point to."
    top = recalled[0]
    return f'In turn {top["turn"]} you asked: "{top["text"]}" (similarity {top["score"]}).'


def _greeting(facts):
    text = f"Hello {facts['name']}!" if "name" in facts else "Hello!"
    if "city" in facts:
        text += f" I have noted that you are from {facts['city']}."
    return text + " How can I help you today?"


def _memory_chunks(session, recalled):
    """Key facts and recalled turns, added after the main chunk in every prompt."""
    extras = []
    if session.facts:
        facts = ", ".join(f"{key.replace('_', ' ')} {value}" for key, value in session.facts.items())
        extras.append({"tag": "MEMORY", "text": f"Key facts: {facts}."})
    for item in recalled:
        extras.append(
            {
                "tag": "MEMORY",
                "text": f"Earlier user turn {item['turn']} (similarity {item['score']}): {item['text']}",
            }
        )
    return extras


def run_agent(message, session):
    """Handle one customer message. session is a Memory object."""
    text = (message or "").strip()
    trace = []
    chunks, refusal, unknown_id = [], None, False

    # Perceive: raw text, order IDs, ticket category, and what memory holds
    tokens = [t.upper() for t in ORDER_TOKEN_RE.findall(text)]
    bad_ids = [t for t in tokens if not is_valid_order_id(t)]
    good_ids = [t for t in tokens if is_valid_order_id(t)]
    category, confidence = classify_ticket(text) if text else (None, 0.0)
    history = session.history_for_prompt()
    dropped = len(session.buffer) - len(history)
    recalled = session.recall(text) if text else []
    remembered = session.facts.get("last_order_id", "")
    stated = Memory.extract_facts(text)
    introduced = ("name" in stated or "city" in stated) and "?" not in text

    # Reason + Act: the first rule that matches decides what happens
    if not text:
        reason = "Rule 1: the message is empty, so there is nothing to answer."
        refusal = "Please type your question and I will be happy to help."
    elif bad_ids:
        reason = f"Rule 2: {bad_ids[0]} is not ORD plus 6 digits, so I will not look anything up."
        refusal = (
            f"Sorry, {bad_ids[0]} does not look like a valid order ID. An order ID is ORD "
            "followed by 6 digits, for example ORD000123. Please check it and send it again."
        )
    elif good_ids:
        reason = (
            f"Rule 3: the message has the order ID {good_ids[0]}, so I look up the order "
            "and check the delay compensation."
        )
        chunks, refusal = _order_lookup(good_ids[0], reason, trace)
        unknown_id = refusal is not None
    elif FACTS_RE.search(text):
        reason = "Rule 4: the customer asks what I remember about them, so I read the key facts."
        _add_step(trace, reason, "read_key_facts", "", dict(session.facts))
        chunks = [{"tag": "MEMORY", "text": _facts_answer(session)}]
    elif RECALL_RE.search(text):
        reason = "Rule 5: the customer asks about an earlier turn, so I use vector recall."
        _add_step(trace, reason, "recall_memory", text, recalled)
        chunks = [{"tag": "MEMORY", "text": _recall_answer(recalled)}]
    elif LATE_RE.search(text):
        if remembered:
            reason = (
                f"Rule 6: the message is about lateness or compensation and memory holds "
                f"order {remembered}, so I use that order."
            )
            chunks, refusal = _order_lookup(remembered, reason, trace)
        else:
            reason = (
                "Rule 6: the message is about lateness but there is no order ID in the "
                "message or in memory, so I ask for it."
            )
            refusal = "Please share your order ID (ORD followed by 6 digits) so I can check the delay."
    elif introduced:
        reason = "Rule 7: the customer is introducing themselves, so I greet them."
        chunks = [{"tag": "MEMORY", "text": _greeting(stated)}]
    else:
        reason = (
            f"Rule 8: no order or memory rule applies (ticket category {category}), "
            "so this is a policy question and I search the policies."
        )
        found = search_policy(text)
        _add_step(trace, reason, "search_policy", text, found)
        hits = [r for r in found["results"] if r["score"] >= MIN_SCORE]
        chunks = [{"tag": r["policy_id"], "text": section_body(r["text"])} for r in hits]

    # Observe: tool results are already in chunks, now build the prompt and answer
    if refusal:
        answer, prompt = refusal, None
    else:
        # with an empty context the mock must refuse, so memory extras are added only
        # when there is a main chunk
        context = chunks + (_memory_chunks(session, recalled) if chunks else [])
        prompt = build_prompt(text, context, history)
        answer = mock_llm(prompt)

    thought = "I have what I need, so I answer from the first context chunk." if trace else reason
    _add_step(trace, thought, "refuse" if refusal else "respond", f"{len(chunks)} context chunks", answer)

    # remember the turn; an order ID that does not exist is not kept as the last order
    if text:
        previous = session.facts.get("last_order_id")
        session.add_user(text)
        session.add_ai(answer)
        if unknown_id:
            if previous:
                session.facts["last_order_id"] = previous
            else:
                session.facts.pop("last_order_id", None)

    return {
        "answer": answer,
        "trace": trace,
        "perceived": {
            "text": text,
            "order_ids": tokens,
            "category": category,
            "confidence": round(float(confidence), 4),
        },
        "tools_called": [s["action"] for s in trace if s["action"] in TOOL_NAMES],
        "memory_tokens": session.count_tokens(history),
        "dropped_turns": dropped,
        "recalled": recalled,
        "history_used": history,
        "prompt": prompt,
    }
