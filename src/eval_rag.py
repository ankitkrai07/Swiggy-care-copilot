"""Part D evaluation: cosine check, retrieval hit rates and the hallucination check.

Run with: python -m src.eval_rag   (after python -m src.rag)
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from src.llm import MIN_SCORE, NO_ANSWER, answer
from src.rag import (FIXED_STORE, SECTION_STORE, cosine_sim, keyword_retrieve,
                     load_store, retrieve)
from src.report_utils import to_md
from src.text import content_tokens, embed_texts

QUESTIONS = [
    ("My food reached after an hour, do I get anything for the wait?", "P01"),
    ("How long until the money is back in my bank account after cancelling?", "P02"),
    ("They forgot to include my raita", "P03"),
    ("The biryani was stone cold and soggy when it arrived", "P04"),
    ("Amount debited from my UPI but the order did not go through", "P05"),
    ("Can I pay by cash for a 3000 rupee order?", "P06"),
    ("I changed my mind right after placing the order, any charge?", "P07"),
    ("Can I use two coupons together?", "P08"),
    ("I got a new SIM and need to update my registered number", "P09"),
    ("The app freezes whenever I open the cart", "P10"),
    ("Do Gold members pay delivery fee on small orders?", "P11"),
    ("Nobody solved my issue for three days, who do I talk to?", "P12"),
]
OUT_OF_SCOPE = [
    "What is the capital of Australia?",
    "Recommend a good laptop under 60000 rupees",
    "How do I invest in mutual funds?",
]


def show(title, table, index=True):
    print(f"\n{title}")
    print(to_md(table, index=index))


def check_cosine(store):
    """Own cosine_sim against scikit-learn on every question x chunk pair."""
    q_vecs = embed_texts([q for q, _ in QUESTIONS]).astype(np.float64)
    c_vecs = store["matrix"].astype(np.float64)
    worst, pairs = 0.0, 0
    for q in q_vecs:
        for c in c_vecs:
            mine = cosine_sim(q, c)
            ref = cosine_similarity(q.reshape(1, -1), c.reshape(1, -1))[0, 0]
            worst = max(worst, abs(mine - ref))
            pairs += 1
    assert worst < 1e-6, f"cosine_sim differs from scikit-learn by {worst}"
    return pairs, worst


def fmt(results, keyword=False):
    if not results:
        return "none"
    top = results[0]
    score = f"{int(top['score'])} words" if keyword else f"{top['score']:.2f}"
    return f"{top['policy_id']} ({score})"


def list_hits(results, keyword=False):
    if not results:
        return "none"
    return ", ".join(f"{r['policy_id']} ({int(r['score']) if keyword else round(r['score'], 2)})"
                     for r in results)


def shared_words(question, store, policy_id):
    text = next(r["text"] for r in store["records"] if r["policy_id"] == policy_id)
    return sorted(set(content_tokens(question)) & set(content_tokens(text)))


def evaluate_retrieval():
    section, fixed = load_store(SECTION_STORE), load_store(FIXED_STORE)
    methods = {"section": lambda q: retrieve(q, 3, section),
               "fixed": lambda q: retrieve(q, 3, fixed),
               "keyword": lambda q: keyword_retrieve(q, 3, section)}
    hits = {name: [0, 0] for name in methods}
    rows, all_results = [], []
    for i, (q, expected) in enumerate(QUESTIONS, 1):
        row = {"#": i, "question": q[:48], "expected": expected}
        results = {}
        for name, search in methods.items():
            res = search(q)
            results[name] = res
            ids = [r["policy_id"] for r in res]
            hits[name][0] += int(bool(ids) and ids[0] == expected)
            hits[name][1] += int(expected in ids)
            row[name + "_top1"] = fmt(res, keyword=(name == "keyword"))
        rows.append(row)
        all_results.append(results)
    show("Top-1 result per question (policy and score)",
         pd.DataFrame(rows), index=False)
    summary = pd.DataFrame([{
        "method": name, "hit@1": f"{h[0]}/12", "hit@3": f"{h[1]}/12",
        "hit@1_pct": 100 * h[0] / 12, "hit@3_pct": 100 * h[1] / 12}
        for name, h in hits.items()])
    show("Hit rates on the 12 labelled questions", summary, index=False)

    print("\nMisses (top-3 for each method that fails at rank 1):")
    for i, (q, expected) in enumerate(QUESTIONS, 1):
        for name in methods:
            res = all_results[i - 1][name]
            if not res or res[0]["policy_id"] != expected:
                line = f"Q{i} [{name}] expected {expected}, got: {list_hits(res, name == 'keyword')}"
                if name == "keyword":
                    line += f" | words shared with {expected}: {shared_words(q, section, expected) or 'none'}"
                print(line)


def hallucination_check():
    rows = []
    for q, expected in QUESTIONS:
        top = retrieve(q, 1)[0]
        reply = answer(q)
        rows.append({"scope": "in", "question": q[:48], "expected": expected,
                     "top1": top["policy_id"], "top1_score": top["score"],
                     "refused": "yes" if reply == NO_ANSWER else "no",
                     "cites_expected": "yes" if reply.endswith(f"[{expected}]") else "no",
                     "reply": reply})
    for q in OUT_OF_SCOPE:
        top = retrieve(q, 1)[0]
        reply = answer(q)
        rows.append({"scope": "out", "question": q[:48], "expected": "-",
                     "top1": top["policy_id"], "top1_score": top["score"],
                     "refused": "yes" if reply == NO_ANSWER else "no",
                     "cites_expected": "-", "reply": reply})
    table = pd.DataFrame(rows)
    show(f"Hallucination check (MIN_SCORE = {MIN_SCORE})",
         table.drop(columns="reply"), index=False)

    inside, outside = table[table.scope == "in"], table[table.scope == "out"]
    correct = int((inside.top1 == inside.expected).sum())
    wrongly_refused = int((inside.refused == "yes").sum())
    refused_out = int((outside.refused == "yes").sum())
    max_out, min_in = outside.top1_score.max(), inside.top1_score.min()
    print(f"\nin-scope questions whose top-1 policy is correct: {correct}/12")
    print(f"in-scope questions wrongly refused: {wrongly_refused}/12")
    print(f"out-of-scope questions refused: {refused_out}/3")
    print(f"highest out-of-scope top-1 score: {max_out:.3f}")
    print(f"lowest in-scope top-1 score: {min_in:.3f}")
    longest = max(len(r.split()) for r in table.reply)
    print(f"longest answer: {longest} words")

    if max_out < min_in:
        suggested = round((max_out + min_in) / 2, 2)
        print(f"scores separate cleanly, suggested MIN_SCORE = {suggested} (midpoint)")
    else:
        suggested = round(max_out + 0.01, 2)
        print(f"scores overlap, suggested MIN_SCORE = {suggested} (just above the highest "
              "out-of-scope score)")
    if abs(suggested - MIN_SCORE) < 1e-9:
        print(f"MIN_SCORE in src/llm.py is {MIN_SCORE}: OK")
    else:
        print(f"MISMATCH: MIN_SCORE in src/llm.py is {MIN_SCORE}. Change it to "
              f"{suggested} and run this script again.")

    print("\nAnswers:")
    for i, r in enumerate(rows, 1):
        print(f"{i}. {r['question']} -> {r['reply']}")
    assert answer(QUESTIONS[0][0]) == answer(QUESTIONS[0][0]), "mock_llm is not deterministic"
    print("\nsame question twice gives the same answer: OK")


def main():
    pairs, worst = check_cosine(load_store(SECTION_STORE))
    print(f"cosine_sim against scikit-learn on {pairs} pairs: largest difference = "
          f"{worst:.2e} (limit 1e-6)")
    evaluate_retrieval()
    hallucination_check()


if __name__ == "__main__":
    main()