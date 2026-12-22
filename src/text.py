"""Ticket text cleaning, a manual TF-IDF, embeddings and classify_ticket (Part C)."""

import math
import re

import joblib
import nltk
from nltk.stem import PorterStemmer, WordNetLemmatizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.data import ROOT

MODELS_DIR = ROOT / "models"
TFIDF_PATH = MODELS_DIR / "ticket_tfidf_v1.pkl"
MLP_PATH = MODELS_DIR / "ticket_mlp_v1.pt"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Which saved classifier classify_ticket uses: "tfidf" or "mlp".
# Set after the comparison in docs/text_report.md.
ROUTING_MODEL = "mlp"

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
# "order #ord000123", "#ord000123" or a bare "ord000123"
ORDER_REF_RE = re.compile(r"(?:order\s*)?#?(?<![a-z])ord\d+")
HASHTAG_RE = re.compile(r"#\w+")
NON_LETTER_RE = re.compile(r"[^a-z\s]")  # punctuation and digits

_stemmer = PorterStemmer()
_lemmatizer = WordNetLemmatizer()


def clean_text(text):
    """Lowercase, strip urls / mentions / order refs / hashtags, drop punctuation
    and digits, and split into tokens. The order of the steps matters: order refs
    go before hashtags so "order #ord000123" is removed as a whole."""
    text = text.lower()
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = ORDER_REF_RE.sub(" ", text)
    text = HASHTAG_RE.sub(" ", text)
    # a space (not "") so that "late-night" becomes two words, not one
    text = NON_LETTER_RE.sub(" ", text)
    return text.split()


def content_tokens(text):
    """Cleaned tokens without stop words. One-letter leftovers (the "t" of "don't")
    are dropped too."""
    return [t for t in clean_text(text)
            if t not in ENGLISH_STOP_WORDS and len(t) > 1]


def preprocess(text):
    """Cleaned, stop words removed, Porter-stemmed. Returns one string so it can be
    passed straight to a scikit-learn vectoriser."""
    return " ".join(_stemmer.stem(t) for t in content_tokens(text))


def stem_word(word):
    return _stemmer.stem(word)


def lemmatize_word(word, pos="v"):
    """WordNet lemma of a word. The corpus is downloaded the first time it is needed."""
    try:
        return _lemmatizer.lemmatize(word, pos)
    except LookupError:
        nltk.download("wordnet", quiet=True)
        return _lemmatizer.lemmatize(word, pos)


# ---- manual TF-IDF ----------------------------------------------------------
def tfidf_details(corpus, doc_index, term):
    """All the numbers behind one tf-idf value. corpus is a list of preprocessed
    strings (words separated by spaces)."""
    doc_terms = corpus[doc_index].split()
    count = doc_terms.count(term)
    total = len(doc_terms)
    n_docs = len(corpus)
    doc_freq = sum(1 for doc in corpus if term in doc.split())
    tf = count / total if total else 0.0
    idf = math.log(n_docs / doc_freq) if doc_freq else 0.0
    return {"term": term, "count": count, "total_terms": total, "tf": tf,
            "n_docs": n_docs, "doc_freq": doc_freq, "idf": idf, "tfidf": tf * idf}


def tfidf_manual(corpus, doc_index, term):
    """tf = count / total terms in the document, idf = ln(N / df), tfidf = tf * idf."""
    return tfidf_details(corpus, doc_index, term)["tfidf"]


# ---- embeddings -------------------------------------------------------------
_embedder = None


def get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer(EMBEDDING_MODEL)
    return _embedder


def embed_texts(texts):
    """One 384-number vector per text (numpy array, one row per text)."""
    return get_embedder().encode(list(texts), show_progress_bar=False)


# ---- the MLP and classify_ticket --------------------------------------------
def build_mlp(n_inputs, n_classes, hidden=128, dropout=0.3):
    import torch.nn as nn
    return nn.Sequential(
        nn.Linear(n_inputs, hidden),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, n_classes),
    )


_cache = {}


def _classify_tfidf(text):
    if "tfidf" not in _cache:
        _cache["tfidf"] = joblib.load(TFIDF_PATH)
    model = _cache["tfidf"]
    proba = model.predict_proba([text])[0]
    best = int(proba.argmax())
    return str(model.classes_[best]), float(proba[best])


def _classify_mlp(text):
    import torch
    if "mlp" not in _cache:
        saved = torch.load(MLP_PATH, weights_only=False)  # our own file, holds lists as well as tensors
        net = build_mlp(saved["n_inputs"], len(saved["classes"]),
                        saved["hidden"], saved["dropout"])
        net.load_state_dict(saved["state_dict"])
        net.eval()  # switch dropout off for prediction
        _cache["mlp"] = (net, saved["classes"])
    net, classes = _cache["mlp"]
    vector = torch.tensor(embed_texts([text]), dtype=torch.float32)
    with torch.no_grad():
        probs = torch.softmax(net(vector), dim=1)[0]
    best = int(probs.argmax())
    return classes[best], float(probs[best])


def classify_ticket(text):
    """Return (category, confidence) from the routing classifier."""
    if ROUTING_MODEL == "mlp":
        return _classify_mlp(text)
    return _classify_tfidf(text)