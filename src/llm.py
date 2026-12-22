"""Prompt building, a deterministic mock LLM and answer() (Part D).

Run with: python -m src.llm   (writes prompts/system_prompt.md)
"""

import re

from src.data import ROOT
from src.rag import retrieve, section_body

PROMPT_PATH = ROOT / "prompts" / "system_prompt.md"
NO_ANSWER = "No policy found for this question."
EMPTY_CONTEXT = "(no relevant context found)"
MAX_ANSWER_WORDS = 60   # the prompt allows 80, the mock stays well under

# Top-1 cosine score below which a question is treated as out of scope.
# Set from the scores printed by python -m src.eval_rag.
MIN_SCORE = 0.21

GOAL = ("You are Swiggy Care Copilot, a support assistant for a food-delivery app. "
        "Answer the customer's question using only the context below.")

CONSTRAINT = """- Answer only from the Context. Do not use outside knowledge.
- Cite the source tag (a policy ID such as P05, or MEMORY) in square brackets at the end of the answer.
- If the Context does not answer the question, reply exactly: No policy found for this question.
- Keep the answer under 80 words."""

FORMAT = ("One short paragraph of plain sentences, no bullet points and no markdown. "
          "End with the source tag in square brackets, for example [P05].")

EXAMPLES = f"""Example 1 (answer found)
Context: [P05] If money is debited but the order fails, the amount is reversed to the original payment method within 48 hours.
Question: My money was deducted but the order failed, what now?
Answer: The debited amount is reversed to your original payment method within 48 hours. [P05]

Example 2 (not answerable)
Context: {EMPTY_CONTEXT}
Question: Which team won the cricket match last night?
Answer: {NO_ANSWER}"""


def build_prompt(query, chunks, history=None):
    """chunks: list of {"tag": "P05" or "MEMORY", "text": ...}, best first.
    history: list of {"role": "user" or "AI", "text": ...}."""
    if chunks:
        context = "\n".join(f"[{c['tag']}] {' '.join(c['text'].split())}" for c in chunks)
    else:
        context = EMPTY_CONTEXT
    parts = [
        f"Goal:\n{GOAL}",
        f"Context:\n{context}",
        f"Constraint:\n{CONSTRAINT}",
        f"Format:\n{FORMAT}",
        f"Example:\n{EXAMPLES}",
    ]
    if history:
        lines = "\n".join(f"{turn['role']}: {turn['text']}" for turn in history)
        parts.append(f"Conversation so far:\n{lines}")
    parts.append(f"Question: {query}\nAnswer:")
    return "\n\n".join(parts)


# ---- mock LLM -------------------------------------------------------------------
CHUNK_LINE_RE = re.compile(r"^\[([^\]]+)\]\s*(.*)$")


def _real_context(prompt):
    """The Context section of the prompt. The examples further down contain their own
    Context lines, so only the first section is read."""
    start = prompt.index("Context:\n") + len("Context:\n")
    end = prompt.index("\n\nConstraint:", start)
    return prompt[start:end]


def _shorten(text):
    """Whole sentences from the start of the chunk, up to MAX_ANSWER_WORDS words."""
    kept, count = [], 0
    for sentence in re.split(r"(?<=[.!?])\s+", text.strip()):
        n = len(sentence.split())
        if kept and count + n > MAX_ANSWER_WORDS:
            break
        kept.append(sentence)
        count += n
    words = " ".join(kept).split()
    return " ".join(words[:MAX_ANSWER_WORDS])  # only cuts a very long first sentence


def mock_llm(prompt):
    """Stand-in for a language model: same prompt in, same answer out. It answers
    from the first context chunk only and ends with that chunk's tag."""
    try:
        context = _real_context(prompt)
    except ValueError:
        return NO_ANSWER
    if EMPTY_CONTEXT in context:
        return NO_ANSWER
    for line in context.splitlines():
        match = CHUNK_LINE_RE.match(line)
        if match:
            tag, text = match.groups()
            return f"{_shorten(text)} [{tag}]"
    return NO_ANSWER


def answer(query, history=None, k=3):
    """Retrieve policy chunks, drop those below MIN_SCORE, build the prompt, ask the mock."""
    hits = [h for h in retrieve(query, k=k) if h["score"] >= MIN_SCORE]
    chunks = [{"tag": h["policy_id"], "text": section_body(h["text"])} for h in hits]
    return mock_llm(build_prompt(query, chunks, history))


def write_system_prompt():
    """Save the part of the prompt that never changes."""
    PROMPT_PATH.parent.mkdir(exist_ok=True)
    text = ("# System prompt (static part)\n\n"
            "build_prompt in src/llm.py adds the Context, Conversation so far and "
            "Question sections for every request. The text below never changes.\n\n"
            f"## Goal\n{GOAL}\n\n## Constraint\n{CONSTRAINT}\n\n"
            f"## Format\n{FORMAT}\n\n## Example\n{EXAMPLES}\n")
    PROMPT_PATH.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    write_system_prompt()
    print(f"saved {PROMPT_PATH}")