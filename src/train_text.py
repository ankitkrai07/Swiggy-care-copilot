"""Part C: text preprocessing report numbers and the two ticket classifiers.

Run with: python -m src.train_text
Saves models/ticket_tfidf_v1.pkl and models/ticket_mlp_v1.pt.
"""

from collections import Counter

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data import RAW_DIR, read_tickets
from src.report_utils import to_md
from src.text import (MLP_PATH, MODELS_DIR, TFIDF_PATH, URL_RE, build_mlp,
                      classify_ticket, content_tokens, embed_texts,
                      lemmatize_word, preprocess, stem_word, tfidf_details)

TEXT_COLUMN = "ticket_text"   # change these two if your tickets.csv differs
LABEL_COLUMN = "category"
RANDOM_STATE = 42

EPOCHS = 200
LEARNING_RATE = 0.01
WEIGHT_DECAY = 1e-4
HIDDEN = 128
DROPOUT = 0.3


def show(title, table, index=True):
    print(f"\n{title}")
    print(to_md(table, index=index))


def shown(text, width=110):
    """Text for the report: links are replaced and long tickets are cut."""
    text = URL_RE.sub("[link]", str(text))
    return text if len(text) <= width else text[:width] + "..."


def matrix_stats(name, matrix):
    cells = matrix.shape[0] * matrix.shape[1]
    zero_pct = 100 * (1 - matrix.nnz / cells)
    return {"representation": name, "rows": matrix.shape[0],
            "columns (vocabulary)": matrix.shape[1], "zero_cells_pct": zero_pct}


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    # tickets = read_tickets('data/raw/tickets.csv').reset_index(drop=True)
    tickets = read_tickets(RAW_DIR / "tickets.csv").reset_index(drop=True)
    texts = tickets[TEXT_COLUMN].astype(str)
    labels = tickets[LABEL_COLUMN]
    classes = sorted(labels.unique())

    counts = labels.value_counts().sort_index().rename("tickets").to_frame()
    show("Class counts", counts)

    # ---- cleaning examples ----------------------------------------------------
    corpus = [preprocess(t) for t in texts]
    sample = tickets.sample(5, random_state=RANDOM_STATE)
    examples = pd.DataFrame({
        "category": sample[LABEL_COLUMN],
        "original": [shown(t) for t in sample[TEXT_COLUMN]],
        "cleaned": [corpus[i] for i in sample.index],
    })
    show("Five tickets before and after preprocessing", examples, index=False)

    # words where Porter stemming and WordNet lemmatisation differ
    word_counts = Counter(w for t in texts for w in content_tokens(t))
    rows = []
    for word, n in word_counts.most_common(60):
        stem, lemma = stem_word(word), lemmatize_word(word, "v")
        if stem != lemma:
            rows.append({"word": word, "count": n, "stem": stem, "lemma": lemma})
    show("Most frequent words where stem and lemma differ (lemma as verb)",
         pd.DataFrame(rows).head(8), index=False)

    # ---- bag of words and tf-idf (whole corpus, descriptive only) --------------
    bow = CountVectorizer().fit_transform(corpus)
    tfidf = TfidfVectorizer().fit_transform(corpus)
    show("Vocabulary and sparsity",
         pd.DataFrame([matrix_stats("Bag of words", bow),
                       matrix_stats("TF-IDF", tfidf)]), index=False)

    # ---- manual tf-idf on the first ticket that contains "refund" --------------
    doc_index = next(i for i, doc in enumerate(corpus) if "refund" in doc.split())
    print(f"\nManual TF-IDF, ticket {doc_index} ({labels[doc_index]}): "
          f"{shown(texts[doc_index])}")
    print(f"cleaned: {corpus[doc_index]}")
    d = tfidf_details(corpus, doc_index, "refund")
    print(f"refund: count = {d['count']}, total terms = {d['total_terms']}, "
          f"tf = {d['count']}/{d['total_terms']} = {d['tf']:.4f}")
    print(f"refund: N = {d['n_docs']}, df = {d['doc_freq']}, "
          f"idf = ln({d['n_docs']}/{d['doc_freq']}) = {d['idf']:.4f}")
    print(f"refund: tf-idf = {d['tf']:.4f} x {d['idf']:.4f} = {d['tfidf']:.4f}")
    top = sorted((tfidf_details(corpus, doc_index, term)
                  for term in set(corpus[doc_index].split())),
                 key=lambda r: r["tfidf"], reverse=True)[:5]
    show("Top 5 terms of that ticket", pd.DataFrame(top)[
        ["term", "count", "total_terms", "tf", "doc_freq", "idf", "tfidf"]],
        index=False)

    # ---- split (the same rows are used for both classifiers) -------------------
    idx_train, idx_test = train_test_split(
        np.arange(len(tickets)), test_size=0.2, stratify=labels,
        random_state=RANDOM_STATE)
    y_train, y_test = labels.iloc[idx_train], labels.iloc[idx_test]
    print(f"\ntrain {len(idx_train)} tickets, test {len(idx_test)} tickets "
          f"({y_test.value_counts().min()} to {y_test.value_counts().max()} per class)")

    # ---- classifier 1: TF-IDF + logistic regression -----------------------------
    tfidf_model = Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=preprocess)),
        ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])
    tfidf_model.fit(texts.iloc[idx_train], y_train)
    pred_tfidf = tfidf_model.predict(texts.iloc[idx_test])
    f1_tfidf = f1_score(y_test, pred_tfidf, average="macro")
    joblib.dump(tfidf_model, TFIDF_PATH)
    print(f"\nClassifier 1 (TF-IDF + LR): test macro-F1 = {f1_tfidf:.4f}")
    show("Classifier 1 confusion matrix (rows = actual, columns = predicted)",
         pd.DataFrame(confusion_matrix(y_test, pred_tfidf, labels=classes),
                      index=classes, columns=classes))

    # ---- classifier 2: MiniLM embeddings + PyTorch MLP --------------------------
    print("\nEmbedding 900 tickets (the model is downloaded the first time)...")
    embeddings = embed_texts(texts)
    assert embeddings.shape[1] == 384, f"expected 384 columns, got {embeddings.shape}"
    print(f"embedding matrix: {embeddings.shape}")

    class_to_int = {c: i for i, c in enumerate(classes)}
    y_all = np.array([class_to_int[c] for c in labels])
    X_tr = torch.tensor(embeddings[idx_train], dtype=torch.float32)
    X_te = torch.tensor(embeddings[idx_test], dtype=torch.float32)
    y_tr = torch.tensor(y_all[idx_train], dtype=torch.long)

    torch.manual_seed(RANDOM_STATE)
    net = build_mlp(384, len(classes), HIDDEN, DROPOUT)
    loss_fn = nn.CrossEntropyLoss()  # takes raw logits, no softmax in the model
    optimizer = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE,
                                 weight_decay=WEIGHT_DECAY)
    loss_log = []
    for epoch in range(1, EPOCHS + 1):
        net.train()
        logits = net(X_tr)                 # 1. forward pass
        loss = loss_fn(logits, y_tr)       # 2. loss
        optimizer.zero_grad()              # 3. clear old gradients
        loss.backward()                    # 4. backward pass
        optimizer.step()                   # 5. update the weights
        if epoch % 10 == 0:
            loss_log.append({"epoch": epoch, "train_loss": loss.item()})
    show("MLP training loss every 10 epochs", pd.DataFrame(loss_log), index=False)

    net.eval()  # dropout off for evaluation
    with torch.no_grad():
        pred_mlp_int = net(X_te).argmax(dim=1).numpy()
    pred_mlp = np.array(classes)[pred_mlp_int]
    f1_mlp = f1_score(y_test, pred_mlp, average="macro")
    torch.save({"state_dict": net.state_dict(), "classes": classes,
                "n_inputs": 384, "hidden": HIDDEN, "dropout": DROPOUT}, MLP_PATH)
    print(f"\nClassifier 2 (MiniLM + MLP): test macro-F1 = {f1_mlp:.4f}")
    show("Classifier 2 confusion matrix (rows = actual, columns = predicted)",
         pd.DataFrame(confusion_matrix(y_test, pred_mlp, labels=classes),
                      index=classes, columns=classes))

    # ---- comparison -------------------------------------------------------------
    show("Per-class F1 on the test set", pd.DataFrame({
        "tfidf_lr": f1_score(y_test, pred_tfidf, labels=classes, average=None),
        "minilm_mlp": f1_score(y_test, pred_mlp, labels=classes, average=None),
    }, index=classes))
    print(f"\nmacro-F1: TF-IDF + LR {f1_tfidf:.4f}, MiniLM + MLP {f1_mlp:.4f}")

    test_texts = texts.iloc[idx_test].to_numpy()
    wrong = np.where((pred_tfidf != y_test.to_numpy()) | (pred_mlp != y_test.to_numpy()))[0]
    errors = pd.DataFrame({
        "ticket": [shown(test_texts[i], 90) for i in wrong],
        "actual": y_test.to_numpy()[wrong],
        "tfidf_lr": pred_tfidf[wrong],
        "minilm_mlp": pred_mlp[wrong],
    })
    print(f"\n{len(wrong)} test tickets are wrong in at least one model "
          f"(TF-IDF {int((pred_tfidf != y_test.to_numpy()).sum())}, "
          f"MLP {int((pred_mlp != y_test.to_numpy()).sum())})")
    show("Wrongly classified test tickets (first 20)", errors.head(20), index=False)

    print("\nclassify_ticket check:",
          classify_ticket("my order has not arrived and it is late"))
    print("saved models/ticket_tfidf_v1.pkl and models/ticket_mlp_v1.pt")


if __name__ == "__main__":
    main()