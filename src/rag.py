"""Policy chunking, embeddings, a plain-file vector store and retrieval (Part D).

Run with: python -m src.rag
Builds the two stores in data/processed/ and prints the chunk counts.
"""

import json
import re

import numpy as np

from src.data import PROCESSED_DIR, RAW_DIR
from src.text import content_tokens, embed_texts

POLICIES_PATH = RAW_DIR / "policies.md"
SECTION_STORE = PROCESSED_DIR / "policy_chunks_section.json"
FIXED_STORE = PROCESSED_DIR / "policy_chunks_fixed.json"
FIXED_SIZE = 200
HEADING_RE = re.compile(r"^## (P\d{2})\b.*$", re.MULTILINE)


def read_policies():
    return POLICIES_PATH.read_text(encoding="utf-8")


def chunk_by_section(text):
    """One chunk per "## Pxx" section, so each chunk is one whole policy."""
    heads = list(HEADING_RE.finditer(text))
    chunks = []
    for i, head in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        chunks.append({
            "chunk_id": head.group(1),
            "policy_id": head.group(1),
            "text": text[head.start():end].strip(),
            "start": head.start(),
            "end": end,
        })
    return chunks


def _policy_for_span(start, end, sections):
    """The policy whose section overlaps the character span the most."""
    best, best_overlap = "none", 0
    for sec in sections:
        overlap = min(end, sec["end"]) - max(start, sec["start"])
        if overlap > best_overlap:
            best, best_overlap = sec["policy_id"], overlap
    return best


def chunk_fixed(text, size=FIXED_SIZE):
    """Cut the file every `size` characters, ignoring the sections. Each chunk is
    labelled with the policy it overlaps most, so it can be scored later."""
    sections = chunk_by_section(text)
    chunks = []
    for n, start in enumerate(range(0, len(text), size)):
        end = min(start + size, len(text))
        piece = text[start:end]
        if not piece.strip():
            continue
        chunks.append({
            "chunk_id": f"F{n:02d}",
            "policy_id": _policy_for_span(start, end, sections),
            "text": piece,
            "start": start,
            "end": end,
        })
    return chunks


def starts_mid_word(text, start):
    """True if the cut right before `start` falls inside a word."""
    return start > 0 and text[start - 1].isalnum() and text[start].isalnum()


def section_body(text):
    """Section text without its heading line, on one line (used inside prompts)."""
    lines = [line for line in text.splitlines() if not line.startswith("#")]
    return " ".join(" ".join(lines).split())


# ---- plain-file store ---------------------------------------------------------
def build_store(chunks, path):
    """Embed the chunks and save chunk id, policy id, text and vector as JSON."""
    vectors = embed_texts([c["text"] for c in chunks])
    assert vectors.shape[1] == 384, f"expected 384 columns, got {vectors.shape}"
    records = [{"chunk_id": c["chunk_id"], "policy_id": c["policy_id"],
                "text": c["text"], "vector": vec.tolist()}
               for c, vec in zip(chunks, vectors)]
    path.write_text(json.dumps(records), encoding="utf-8")
    return len(records)


_stores = {}


def load_store(path=SECTION_STORE):
    """Read a store once and keep the vectors as one matrix."""
    key = str(path)
    if key not in _stores:
        records = json.loads(path.read_text(encoding="utf-8"))
        _stores[key] = {"records": records,
                        "matrix": np.array([r["vector"] for r in records])}
    return _stores[key]


# ---- retrieval ----------------------------------------------------------------
def cosine_sim(a, b):
    """Cosine similarity of two vectors: dot product divided by the two lengths."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    length = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / length) if length else 0.0


def retrieve(query, k=3, store=None):
    """Top-k chunks for a query, best first. `store` comes from load_store;
    the default is the section store."""
    store = store or load_store(SECTION_STORE)
    query_vec = embed_texts([query])[0]
    scores = [cosine_sim(query_vec, vec) for vec in store["matrix"]]
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    return [{"chunk_id": store["records"][i]["chunk_id"],
             "policy_id": store["records"][i]["policy_id"],
             "text": store["records"][i]["text"],
             "score": scores[i]} for i in order]


def keyword_retrieve(query, k=3, store=None):
    """Baseline: count the words a chunk shares with the query (stop words removed,
    no stemming). Chunks sharing no word are not returned."""
    store = store or load_store(SECTION_STORE)
    words = set(content_tokens(query))
    scored = []
    for rec in store["records"]:
        overlap = len(words & set(content_tokens(rec["text"])))
        if overlap > 0:
            scored.append((overlap, rec))
    scored.sort(key=lambda pair: pair[0], reverse=True)  # stable: ties keep policy order
    return [{"chunk_id": rec["chunk_id"], "policy_id": rec["policy_id"],
             "text": rec["text"], "score": float(n)} for n, rec in scored[:k]]


def main():
    text = read_policies()
    sections = chunk_by_section(text)
    assert len(sections) == 12, f"expected 12 section chunks, found {len(sections)}"
    fixed = chunk_fixed(text)
    print(f"policies.md: {len(text)} characters")
    print(f"section chunks: {len(sections)}")
    print("characters per section chunk: "
          + ", ".join(f"{c['chunk_id']}={len(c['text'])}" for c in sections))
    print(f"fixed chunks of {FIXED_SIZE} characters: {len(fixed)}")

    mid = [c for c in fixed if starts_mid_word(text, c["start"])]
    print(f"{len(mid)} of {len(fixed)} fixed chunks start in the middle of a word")
    for c in mid[:3]:
        flat = " ".join(c["text"].split())
        print(f"\nfixed chunk {c['chunk_id']} (labelled {c['policy_id']}):\n  {flat}")

    n1 = build_store(sections, SECTION_STORE)
    n2 = build_store(fixed, FIXED_STORE)
    print(f"\nsaved {n1} section chunks to {SECTION_STORE.name} "
          f"and {n2} fixed chunks to {FIXED_STORE.name}")


if __name__ == "__main__":
    main()