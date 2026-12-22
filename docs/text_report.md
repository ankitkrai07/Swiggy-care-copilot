# Text report

Numbers come from `python -m src.train_text` (random_state=42). The code is in
`src/text.py` and `src/train_text.py`.

## 1. The tickets

tickets.csv has 900 tickets, 150 in each of the six categories.

| category              | tickets |
| --------------------- | ------- |
| app_or_account        | 150     |
| food_quality          | 150     |
| late_delivery         | 150     |
| payment_failure       | 150     |
| refund_status         | 150     |
| wrong_or_missing_item | 150     |

## 2. Cleaning

`clean_text` works in this order: lowercase; remove URLs; remove @mentions; remove
order references such as "order #ORD000123"; remove hashtags; replace punctuation
and digits by spaces; split into tokens. Order references go before hashtags,
otherwise the hashtag rule would remove only "#ord000123" and leave the word
"order" behind. Check: `clean_text("Order #ORD000123 is very LATE!! @swiggy_care #angry waiting 45 mins")`
returns `['is', 'very', 'late', 'waiting', 'mins']`.

`preprocess` then removes stop words (scikit-learn's English list, plus one-letter
leftovers) and applies Porter stemming. It returns one string per ticket.

| category        | original                                                                                                          | cleaned                                                            |
| --------------- | ----------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| payment_failure | the wallet payment did not go through yet money is gone, also unable to update my delivery address in the appl... | wallet payment did money gone unabl updat deliveri address applic  |
| app_or_account  | the promo code field does not load and the screen goes blank, need a quick solution                               | promo code field doe load screen goe blank need quick solut        |
| late_delivery   | I have been waiting since 46 minutes beyond the promised time, please help                                        | wait minut promis time help                                        |
| refund_status   | Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the ex... | cancel order week money return pack wrong item forgot extra urgent |
| late_delivery   | food still has not reached me after waiting so long, kindly resolve                                               | food reach wait long kindli resolv                                 |

Digits ("46") disappear. The stop-word list contains "not", so negation is lost
("does not load" becomes "doe load"). This is a known weakness of stop-word
removal. It matters little here because the category depends on the topic words,
not on negation.

**Stemming or lemmatization.** Porter stemming is used. The table shows words
where the two techniques differ (lemma taken as a verb with WordNet).

| word     | count | stem     | lemma    |
| -------- | ----- | -------- | -------- |
| received | 86    | receiv   | receive  |
| delivery | 83    | deliveri | delivery |
| stuck    | 78    | stuck    | stick    |

A stem need not be a real word ("receiv", "deliveri"), but all forms of a word
collapse to the same token, which is all a bag-of-words model needs. Stemming is
fast and needs no part-of-speech tag. Lemmatization gives real words but depends on
the tag: as a verb, "minutes" and "delivery" are left unchanged, while "stuck"
becomes "stick" and "got" becomes "get".

## 3. Bag of words and TF-IDF

Both matrices are built on the 900 preprocessed tickets only to describe them. The
classifier fits its own vectoriser on the training tickets.

| representation | rows | columns (vocabulary) | zero_cells_pct |
| -------------- | ---- | -------------------- | -------------- |
| Bag of words   | 900  | 170                  | 96.125         |
| TF-IDF         | 900  | 170                  | 96.125         |

The vocabulary is only 170 stems. 96.125 percent of cells are zero, so a ticket
holds about 6.6 different stems on average (170 x 3.875 percent). TF-IDF has the
same shape and the same zero share because it only re-weights the cells that
are already non-zero.

## 4. TF-IDF by hand

`tfidf_manual(corpus, doc_index, term)` uses tf = count / total terms in the
ticket and idf = ln(N / df), where N = 900 tickets and df is the number of tickets
containing the term. Ticket 0 (refund_status): "I was promised a refund but nothing
has come back to my account, very disappointed!!!". Cleaned: `promis refund come
account disappoint` (5 terms).

- tf("refund") = 1 / 5 = 0.2000
- idf("refund") = ln(900 / 129) = 1.9426, because 129 of the 900 tickets contain "refund"
- tf-idf("refund") = 0.2000 x 1.9426 = 0.3885

The ticket has only 5 terms, so its top 5 are all of them:

| term       | count | total_terms | tf    | doc_freq | idf   | tfidf |
| ---------- | ----- | ----------- | ----- | -------- | ----- | ----- |
| come       | 1     | 5           | 0.200 | 25       | 3.584 | 0.717 |
| promis     | 1     | 5           | 0.200 | 54       | 2.813 | 0.563 |
| account    | 1     | 5           | 0.200 | 66       | 2.613 | 0.523 |
| disappoint | 1     | 5           | 0.200 | 71       | 2.540 | 0.508 |
| refund     | 1     | 5           | 0.200 | 129      | 1.943 | 0.389 |

All five terms have the same tf, so the ranking comes from idf alone. The rarer a
term, the higher its weight: "come" (25 tickets) scores highest and "refund"
(129 tickets) scores lowest, even though "refund" names the category. These manual
values differ from scikit-learn's `TfidfVectorizer`, which uses a smoothed idf and
L2 normalisation. The classifier uses the scikit-learn version.

## 5. Classifier 1: TF-IDF + logistic regression

The 900 tickets were split 80/20, stratified on category, random_state=42: 720 for
training and 180 for testing (30 per class). The pipeline is `TfidfVectorizer`
(on the preprocessed text, fitted on the training tickets only) followed by
`LogisticRegression`. Test macro-F1 = **0.9500**, above the 0.85 target.
It is saved as `models/ticket_tfidf_v1.pkl`.

|                       | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item |
| --------------------- | -------------- | ------------ | ------------- | --------------- | ------------- | --------------------- |
| app_or_account        | 28             | 0            | 1             | 1               | 0             | 0                     |
| food_quality          | 1              | 28           | 0             | 0               | 0             | 1                     |
| late_delivery         | 1              | 0            | 29            | 0               | 0             | 0                     |
| payment_failure       | 0              | 0            | 0             | 30              | 0             | 0                     |
| refund_status         | 1              | 0            | 0             | 1               | 27            | 1                     |
| wrong_or_missing_item | 0              | 0            | 1             | 0               | 0             | 29                    |

171 of 180 tickets are correct. payment_failure is perfect, and app_or_account is the
weakest class (F1 0.918).

## 6. Classifier 2: MiniLM embeddings + PyTorch MLP

Each ticket is turned into a vector by `all-MiniLM-L6-v2`. The matrix is 900 x 384
(the code asserts 384 columns). The network is Linear(384, 128), ReLU, Dropout(0.3),
Linear(128, 6). It is trained on the same 720 tickets with `CrossEntropyLoss` on the
raw logits (no softmax in the model), Adam with learning rate 0.01 and weight decay
1e-4 (plus the dropout), for 200 epochs on the full training set per step. Each epoch
runs the five steps: forward pass, loss, `zero_grad`, `backward`, `step`. The model is
switched to `eval()` before testing, which turns dropout off.

| epoch | train_loss |
| ----- | ---------- |
| 10    | 0.439      |
| 20    | 0.098      |
| 30    | 0.039      |
| 40    | 0.022      |
| 50    | 0.013      |
| 60    | 0.011      |
| 70    | 0.008      |
| 80    | 0.010      |
| 90    | 0.010      |
| 100   | 0.011      |
| 110   | 0.011      |
| 120   | 0.011      |
| 130   | 0.010      |
| 140   | 0.011      |
| 150   | 0.010      |
| 160   | 0.007      |
| 170   | 0.010      |
| 180   | 0.008      |
| 190   | 0.008      |
| 200   | 0.007      |

The loss falls fast and is flat at about 0.01 from epoch 60, so the extra epochs add
little. Test macro-F1 = **0.9833**. The model is saved as `models/ticket_mlp_v1.pt`.

|                       | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item |
| --------------------- | -------------- | ------------ | ------------- | --------------- | ------------- | --------------------- |
| app_or_account        | 29             | 0            | 0             | 1               | 0             | 0                     |
| food_quality          | 0              | 29           | 0             | 0               | 1             | 0                     |
| late_delivery         | 1              | 0            | 29            | 0               | 0             | 0                     |
| payment_failure       | 0              | 0            | 0             | 30              | 0             | 0                     |
| refund_status         | 0              | 0            | 0             | 0               | 30            | 0                     |
| wrong_or_missing_item | 0              | 0            | 0             | 0               | 0             | 30                    |

## 7. Comparison

| class                 | tfidf_lr F1 | minilm_mlp F1 |
| --------------------- | ----------- | ------------- |
| app_or_account        | 0.918       | 0.967         |
| food_quality          | 0.966       | 0.983         |
| late_delivery         | 0.951       | 0.983         |
| payment_failure       | 0.968       | 0.984         |
| refund_status         | 0.947       | 0.984         |
| wrong_or_missing_item | 0.951       | 1.000         |
| **macro-F1**          | **0.9500**  | **0.9833**    |

The MLP is better or equal in every class. 10 of the 180 test tickets are wrong in at
least one model (TF-IDF 9, MLP 3). Two tickets (7 and 10) are wrong in both. Texts
are cut at 90 characters.

| #   | ticket                                                                                        | actual                | tfidf_lr              | minilm_mlp            | likely cause                                                                                                                                                                                                             |
| --- | --------------------------------------------------------------------------------------------- | --------------------- | --------------------- | --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 1   | Cancelled my order last week and the money has not returned, also they packed the wrong it... | refund_status         | wrong_or_missing_item | refund_status         | The second complaint ("packed the wrong item") brings strong wrong_or_missing_item words. A bag of words weighs both complaints equally.                                                                                 |
| 2   | refund shows processed but I have not received it in my bank, also transaction declined er... | refund_status         | payment_failure       | refund_status         | "transaction declined" is payment_failure vocabulary.                                                                                                                                                                    |
| 3   | cancelled my order last week and the money has not returned, also the app crashes every ti... | refund_status         | app_or_account        | refund_status         | "app crashes" in the second clause.                                                                                                                                                                                      |
| 4   | MY COLD COFFEE WAS NOT IN THE PACKAGE AT ALL, ALSO THE DELIVERY PARTNER IS TAKING FOREVER ... | wrong_or_missing_item | late_delivery         | wrong_or_missing_item | "delivery partner is taking forever" is typical late_delivery wording. Stop-word removal also drops "not", so "cold coffee package" says little about a missing item.                                                    |
| 5   | The food was cold and tasted stale when it arrived, also i was promised a refund but nothi... | food_quality          | food_quality          | refund_status         | Only the MLP is wrong. The refund complaint is longer and stronger than the food one, so the whole-sentence embedding moves towards refund_status.                                                                       |
| 6   | FOUND A HAIR IN MY BUTTER NAAN, THIS IS UNHYGIENIC, ALSO THE APP CRASHES EVERY TIME I OPEN... | food_quality          | app_or_account        | food_quality          | "app crashes every time" matches common app_or_account wording, while "hair" and "unhygienic" are specific words with little weight.                                                                                     |
| 7   | the delivery partner is taking forever and the tracker is stuck, also the promo code field... | late_delivery         | app_or_account        | app_or_account        | Both wrong. "tracker is stuck" and "promo code field" both sound like app problems, so the ticket is genuinely ambiguous.                                                                                                |
| 8   | kyc verification is stuck and I cannot continue, also the delivery partner is taking forev... | app_or_account        | late_delivery         | app_or_account        | "delivery partner is taking forever" in the second clause. "stuck" is also common in late_delivery tickets.                                                                                                              |
| 9   | the masala dosa was spilled everywhere and the packing was leaking, also the item I paid f... | food_quality          | wrong_or_missing_item | food_quality          | The second complaint ("the item I paid f...", probably a missing item) and the word "packing", which also appears in wrong_or_missing_item tickets.                                                                      |
| 10  | unable to update my delivery address in the application, also the wallet payment did not g... | app_or_account        | payment_failure       | payment_failure       | Both wrong. A training ticket with the same two complaints in the opposite order ("the wallet payment did not go through ... also unable to update my delivery address in the application") is labelled payment_failure. |

**Pattern.** All 10 wrong tickets contain "also": they report two problems, and
the label is the first one. A bag of words cannot see the order of the clauses, so
a strong word in the second clause can outvote the first. Tickets 10 and its
training twin show that the order alone decides the label. The sentence embedding
keeps more of the context, which is the likely reason the MLP makes fewer of these
mistakes (7 of the 9 TF-IDF errors are fixed by the MLP), but it still fails on the
most ambiguous tickets.

## 8. Choice for routing

**The routing classifier is MiniLM + MLP.** It has the higher test macro-F1 (0.9833
against 0.9500, 3 errors against 9 out of 180). The embedding model is needed for
policy retrieval in Part D anyway, so it adds no new dependency. The costs are an
embedding call for every message and a model that is harder to inspect than
logistic regression. `models/ticket_tfidf_v1.pkl` stays as a lightweight fallback.
Both models pass the 0.85 target.

Limitation: this choice was made on the test set (the one place the brief allows
it), and the gap is only 6 tickets out of 180, so it may not hold on new tickets
and the reported test F1 of the chosen model is slightly optimistic.

`classify_ticket(text)` in `src/text.py` returns (category, confidence), the
category with the highest softmax probability and that probability. It returns
`late_delivery` for "my order has not arrived and it is late". The switch
`ROUTING_MODEL` in `src/text.py` selects the classifier.
