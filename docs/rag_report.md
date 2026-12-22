# RAG report (Part D)

## 1. Chunking

policies.md has 2,976 characters and 12 policies (P01 to P12).

| chunker                                  | chunks | note                                                 |
| ---------------------------------------- | ------ | ---------------------------------------------------- |
| section (split at each `## Pxx` heading) | 12     | one chunk per policy, 205 to 303 characters each     |
| fixed (200 characters, no overlap)       | 15     | each chunk labelled with the policy it overlaps most |

7 of the 15 fixed chunks start in the middle of a word. Three examples:

- F02 (labelled P02): `ent method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, ...` It starts inside "payment".
- F03 (labelled P03): `aced. ## P03 - Missing or Wrong Items A missing or incorrect item must be reported ...` It starts inside "placed", and it also contains the P03 heading, so it holds the end of P02 and the start of P03.
- F05 (labelled P05): `und of up to 100 percent of the affected item value and the restaurant is flagged for review. ## P05 - Failed Payments ...` It starts inside "refund" and carries the tail of P04 together with the start of P05.

The section chunker keeps each policy whole and always has the policy ID in the chunk. The fixed chunker cuts policies apart and mixes neighbouring ones.

## 2. Embeddings and cosine check

Chunks and questions are embedded with all-MiniLM-L6-v2 (384 columns). `cosine_sim` in `src/rag.py` is my own implementation. I compared it with scikit-learn's `cosine_similarity` on 144 pairs (12 questions x 12 section chunks). The largest difference was 4.44e-16, against a limit of 1e-6.

The stores are plain JSON files in `data/processed/` (`policy_chunks_section.json` and `policy_chunks_fixed.json`). Each holds the chunk ID, the text and the vector.

## 3. Top-1 result for each question

Format: policy (score). The keyword score is the number of shared words after removing stop words.

| #   | question                                                              | expected | section    | fixed      | keyword |
| --- | --------------------------------------------------------------------- | -------- | ---------- | ---------- | ------- |
| 1   | My food reached after an hour, do I get anything for the wait?        | P01      | P04 (0.45) | P04 (0.41) | P04 (2) |
| 2   | How long until the money is back in my bank account after cancelling? | P02      | P02 (0.53) | P02 (0.48) | P05 (1) |
| 3   | They forgot to include my raita                                       | P03      | P03 (0.31) | P03 (0.27) | none    |
| 4   | The biryani was stone cold and soggy when it arrived                  | P04      | P04 (0.28) | P04 (0.25) | P04 (1) |
| 5   | Amount debited from my UPI but the order did not go through           | P05      | P05 (0.52) | P05 (0.47) | P02 (2) |
| 6   | Can I pay by cash for a 3000 rupee order?                             | P06      | P06 (0.55) | P06 (0.50) | P01 (1) |
| 7   | I changed my mind right after placing the order, any charge?          | P07      | P07 (0.41) | P07 (0.48) | P07 (3) |
| 8   | Can I use two coupons together?                                       | P08      | P08 (0.42) | P08 (0.38) | none    |
| 9   | I got a new SIM and need to update my registered number               | P09      | P09 (0.49) | P09 (0.36) | P09 (2) |
| 10  | The app freezes whenever I open the cart                              | P10      | P10 (0.53) | P10 (0.41) | P10 (1) |
| 11  | Do Gold members pay delivery fee on small orders?                     | P11      | P11 (0.66) | P06 (0.48) | P11 (4) |
| 12  | Nobody solved my issue for three days, who do I talk to?              | P12      | P03 (0.33) | P12 (0.30) | P02 (1) |

| method           | hit@1         | hit@3         |
| ---------------- | ------------- | ------------- |
| section chunks   | 10/12 (83.3%) | 11/12 (91.7%) |
| fixed chunks     | 10/12 (83.3%) | 11/12 (91.7%) |
| keyword baseline | 5/12 (41.7%)  | 6/12 (50.0%)  |

## 4. Why methods fail

**Keyword baseline (vocabulary gaps).** Customers and policies use different words.

- Q3 "raita" and Q8 "coupons" share no word with the policy text, which says "missing or incorrect item" and "promo code". Both return nothing.
- Q2 says "money back in my bank account", while P02 says "refunds" and "payment method". No shared word.
- Q12 says "nobody solved", and P12 shares no word with it.
- Q5 matched P02 on two common words, and the only word shared with P05 was "order". Q6 shared only "cash" with P06, which tied with several other policies at one word.

Embeddings handle these because they match meaning, not spelling. That is why they get 10/12 where keywords get 5/12.

**Embeddings, section chunks.**

- Q1 returns P04 (0.45) ahead of P01 (0.37). The question talks about food arriving after "an hour", and P04 is also about food and has "within 1 hour" in it, so it looks closer than the delay policy. P01 is still at rank 2, so hit@3 is satisfied.
- Q12 misses entirely: P12 is not in the top 3 (P03 0.33, P10 0.24, P05 0.23). My reading is that the question says "three days" while the policy talks in hours, and a small embedding model does not connect them. I have not tested this explanation.

**Embeddings, fixed chunks.**

- Fixed chunks fail on different questions. Q12 is found at rank 1 (0.30), probably because a chunk boundary happened to isolate the escalation text. Q11 is lost completely: P06 (0.48) wins and P11 is not in the top 3.
- Cutting policies at 200 characters splits a policy across chunks, and a split chunk carries less of the policy's meaning. Section chunks scored higher than fixed chunks on 11 of the 12 questions (Q7 is the exception). So the two methods tie on hit rates, but section chunks are the safer choice and also keep the policy ID.

## 5. Hallucination check and MIN_SCORE

Top-1 section scores:

- In-scope, 12 questions: from 0.276 (Q4, biryani) to 0.662 (Q11, Gold members).
- Out-of-scope: capital of Australia 0.021, laptop under 60000 rupees 0.138, mutual funds 0.046.

The first run used a placeholder `MIN_SCORE = 0.30`. It refused Q4 (0.276), an in-scope question, so one of 12 in-scope questions was wrongly refused. The scores separate cleanly: the highest out-of-scope score is 0.138 and the lowest in-scope score is 0.276. I set `MIN_SCORE` to the midpoint, 0.21.

Results with `MIN_SCORE = 0.21`:

| check                                                                    | result              |
| ------------------------------------------------------------------------ | ------------------- |
| in-scope questions whose top-1 policy is correct                         | 10/12               |
| in-scope questions wrongly refused                                       | 0/12                |
| out-of-scope questions refused with "No policy found for this question." | 3/3                 |
| longest answer                                                           | 45 words (limit 80) |
| same question twice gives the same answer                                | yes                 |

The two in-scope questions with the wrong policy are Q1 (answered with P04) and Q12 (answered with P03). The score threshold cannot catch these, because their scores (0.446 and 0.332) are well above 0.21. The mock LLM only quotes the first chunk, so it never invents text, but for these two questions the quoted policy does not answer the question. A threshold only separates unrelated questions from related ones, not a right policy from a neighbouring wrong one.

**Limitation.** The same 15 questions were used to choose `MIN_SCORE` and to report the result, so the 3/3 refusal and 0/12 wrongly refused are optimistic. There are only 3 out-of-scope questions, and the gap between 0.138 and 0.276 is just what these 15 questions happened to produce. A different out-of-scope question that mentions refunds or orders could score above 0.21 and get an answer.

## 6. RAG versus fine-tuning

- RAG is the better choice for policy answers. When a policy changes, I edit policies.md and rebuild the store in seconds. Fine-tuning would need new training data and a new training run.
- Every RAG answer carries a policy ID, so a person can check where it came from. A fine-tuned model stores facts in its weights and cannot point to a source.
- Fine-tuning needs labelled examples and compute. Retrieval needs only the text and an embedding model that runs on CPU.
- A trained model beats retrieval when the task is predicting a label from patterns, not looking up a passage. The ticket classifier is an example. MiniLM embeddings with a small MLP reached macro-F1 0.983 on routing tickets into six categories. Retrieval over policies cannot output "late_delivery" for a ticket, because no policy text says which category a complaint belongs to.
- Fine-tuning also suits fixed style or output format, such as always answering in a set structure. Retrieval only supplies facts.
- The weakness of retrieval showed here: Q1 and Q12 retrieved the wrong policy, because retrieval depends on the wording match between question and chunk.
