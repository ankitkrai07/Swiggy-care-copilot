"""Conversation memory: a turn buffer, key facts and a vector store of user turns."""

import re

import numpy as np

from src.text import embed_texts

MAX_CONTEXT_TOKENS = 150  # counted in words

NAME_RE = re.compile(r"\b(?:I am|[Mm]y name is)\s+([A-Z][a-z]+)")
CITY_RE = re.compile(r"\bfrom\s+([A-Z][a-z]+(?: [A-Z][a-z]+)?)")
ORDER_RE = re.compile(r"\bORD\d{6}\b", re.IGNORECASE)


class Memory:
    def __init__(self):
        self.buffer = []       # every turn, {"role": "user" or "AI", "text": ...}; never deleted
        self.facts = {}        # name, city, last_order_id
        self.user_turns = []   # one entry per user turn: turn number, text, vector

    @staticmethod
    def extract_facts(text):
        facts = {}
        name = NAME_RE.search(text)
        if name:
            facts["name"] = name.group(1)
        city = CITY_RE.search(text)
        if city:
            facts["city"] = city.group(1)
        orders = ORDER_RE.findall(text)
        if orders:
            facts["last_order_id"] = orders[-1].upper()
        return facts

    def add_user(self, text):
        self.buffer.append({"role": "user", "text": text})
        self.facts.update(self.extract_facts(text))
        vector = embed_texts([text])[0]
        self.user_turns.append(
            {"turn": len(self.user_turns) + 1, "text": text, "vector": vector}
        )

    def add_ai(self, text):
        self.buffer.append({"role": "AI", "text": text})

    @staticmethod
    def count_tokens(turns):
        return sum(len(t["text"].split()) for t in turns)

    def history_for_prompt(self):
        """Most recent turns that fit in MAX_CONTEXT_TOKENS.

        Older turns are left out of this view but stay in self.buffer.
        """
        view = []
        used = 0
        for turn in reversed(self.buffer):
            size = len(turn["text"].split())
            if used + size > MAX_CONTEXT_TOKENS:
                break
            view.append(turn)
            used += size
        view.reverse()
        return view

    def recall(self, query, k=2):
        """Return the k earlier user turns closest to the query by cosine similarity."""
        if not self.user_turns:
            return []
        query_vec = embed_texts([query])[0]
        matrix = np.vstack([t["vector"] for t in self.user_turns])
        # same formula as cosine_sim in src/rag.py: dot product over the two norms
        scores = matrix @ query_vec / (
            np.linalg.norm(matrix, axis=1) * np.linalg.norm(query_vec)
        )
        best = np.argsort(-scores)[:k]
        return [
            {
                "turn": self.user_turns[i]["turn"],
                "text": self.user_turns[i]["text"],
                "score": round(float(scores[i]), 3),
            }
            for i in best
        ]