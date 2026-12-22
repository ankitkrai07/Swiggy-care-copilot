# Agent report (Part E)

## 1. How the agent works

`run_agent(message, session)` in `src/agent.py` handles one message in four stages.

- **Perceive.** It keeps the raw text, finds order-like tokens with a regex (`ORD` followed by digits), runs `classify_ticket` (the MiniLM + MLP model from Part C) to get a category and confidence, and reads the memory (buffer view, key facts, vector recall).
- **Reason.** It checks the rules below in order. The first rule that matches decides the action, and the rule is written into the trace as a "Thought" string.
- **Act.** It calls the tool or reads memory. Every tool returns a dict.
- **Observe.** The tool result becomes the first chunk of the Context section of `build_prompt`. For memory questions that first chunk is tagged `[MEMORY]`. Then `mock_llm` answers.

Each trace entry has the keys `thought`, `action`, `action_input` and `observation`.

### Rule table

| #   | condition (checked in this order)                                                           | action                                                                                                                 | tools called                                |
| --- | ------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- | ------------------------------------------- |
| 1   | message is empty                                                                            | polite refusal                                                                                                         | none                                        |
| 2   | message has an order-like token that is not ORD + exactly 6 digits (for example ORD00026)   | polite refusal that explains the format                                                                                | none                                        |
| 3   | message has a well-formed order ID                                                          | `get_order_details`, then `check_delay_compensation`. If the order is not found, refuse politely after the first call. | get_order_details, check_delay_compensation |
| 4   | message asks about the customer's own name or order ("my name", "which order", "remind me") | answer from key facts, tagged [MEMORY]                                                                                 | none                                        |
| 5   | message asks about an earlier turn ("what did I ask", "earlier", "previously")              | answer from vector recall, tagged [MEMORY]                                                                             | none                                        |
| 6   | message is about lateness or compensation (late, delay, compensat...)                       | use the remembered order ID with the two order tools. If memory has no order ID, ask for one.                          | get_order_details, check_delay_compensation |
| 7   | customer introduces themselves ("I am X", "from Y") and does not ask a question             | greeting that uses the name and city, tagged [MEMORY]                                                                  | none                                        |
| 8   | anything else                                                                               | policy question: `search_policy`, keep results with score at least `MIN_SCORE` (0.21)                                  | search_policy                               |

Rule 3 applies whatever the ticket category is. The category does not choose the order path. It is stored in the `perceived` part of the result, and it appears in the Thought string for rule 8, the policy-question path.

Other design choices:

- If a message has both a malformed and a well-formed ID, rule 2 wins, because I do not want to look up one order when the customer may have typed the wrong one.
- An order ID that does not exist (ORD999999) is not saved as the "last order" in key facts. Otherwise "compensation for it" later would look up a missing order. The previous last order is kept.
- With an empty context the prompt marks the context as insufficient, and `mock_llm` returns `No policy found for this question.`

## 2. Memory

`Memory` in `src/memory.py` has three parts.

- **Buffer.** A list of every turn as `{"role": "user" or "AI", "text": ...}`. Nothing is deleted from it. `history_for_prompt()` returns only the most recent turns that fit within `MAX_CONTEXT_TOKENS = 150` (counted in words). Older turns are left out of this view and stay stored.
- **Key facts.** A dict with `name` ("I am X" or "My name is X"), `city` ("from X") and `last_order_id`. The agent reads it with `.get()` and a default.
- **Vector memory.** Each user turn is embedded with MiniLM (384 columns). `recall(query, k=2)` returns the two earlier user turns with the highest cosine similarity, with turn number and score.

The prompt contains the key facts and the recalled turns as extra `[MEMORY]` chunks after the main chunk, and the buffer view as "Conversation so far".

In the transcript, "buffer view" is the number of words in the turns passed to the prompt for that message (before the current message is added). "Left out" is the number of stored entries (user and AI messages) that did not fit in the view. Recall is also run before the current message is stored, so it only shows earlier turns.

## 3. The 12-turn session

Every turn started from the same `Memory` object. Tools called are listed by name.

**Turn 1** (rule 7). User: Hi, I am Aarav from Pune.
Answer: Hello Aarav! I have noted that you are from Pune. How can I help you today? [MEMORY]
Tools: none. Buffer view: 0 tokens, 0 left out. Recalled: none.

**Turn 2** (rule 3). User: My order ORD000266 was very late.
Answer: Order ORD000266 was promised in 30 minutes and arrived in 134 minutes. It was 104 minutes late, so under policy P01 you get compensation of INR 100. [P01]
Tools: get_order_details, check_delay_compensation. Buffer view: 23 tokens, 0 left out. Recalled: turn 1 (0.152).

**Turn 3** (rule 6). User: Will I get any compensation for it?
Answer: Order ORD000266 was promised in 30 minutes and arrived in 134 minutes. It was 104 minutes late, so under policy P01 you get compensation of INR 100. [P01]
Tools: get_order_details, check_delay_compensation. Buffer view: 57 tokens, 0 left out. Recalled: turn 2 (0.113), turn 1 (0.045).

**Turn 4** (rule 8). User: Also what is the refund timeline for UPI?
Answer: Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]
Tools: search_policy. Buffer view: 92 tokens, 0 left out. Recalled: turn 2 (0.271), turn 3 (0.218).

**Turn 5** (rule 8). User: Can I use two promo codes next time?
Answer: Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]
Tools: search_policy. Buffer view: 145 tokens, 0 left out. Recalled: turn 2 (0.24), turn 3 (0.153).

**Turn 6** (rule 8). User: How do I change my registered mobile number?
Answer: The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]
Tools: search_policy. Buffer view: 123 tokens, 4 left out. Recalled: turn 5 (0.22), turn 2 (0.135).

**Turn 7** (rule 8). User: Do Gold members get free delivery?
Answer: Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]
Tools: search_policy. Buffer view: 130 tokens, 6 left out. Recalled: turn 2 (0.192), turn 3 (0.188).

**Turn 8** (rule 8). User: The app freezes on the cart page.
Answer: For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]
Tools: search_policy. Buffer view: 115 tokens, 8 left out. Recalled: turn 2 (0.188), turn 7 (0.13).

**Turn 9** (rule 8). User: What is the cancellation fee after the restaurant accepts?
Answer: An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]
Tools: search_policy. Buffer view: 148 tokens, 9 left out. Recalled: turn 4 (0.324), turn 7 (0.307).

**Turn 10** (rule 8). User: Is Cash on Delivery allowed for a 2500 rupee order?
Answer: Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06]
Tools: search_policy. Buffer view: 131 tokens, 12 left out. Recalled: turn 7 (0.42), turn 9 (0.23).

**Turn 11** (rule 4). User: Remind me which order I complained about and what is my name?
Answer: From what you told me, your name is Aarav and the last order you mentioned is ORD000266. [MEMORY]
Tools: none. Buffer view: 134 tokens, 14 left out. Recalled: turn 2 (0.492), turn 3 (0.188).

**Turn 12** (rule 5). User: What did I ask earlier about changing my number?
Answer: In turn 6 you asked: "How do I change my registered mobile number?" (similarity 0.555). [MEMORY]
Tools: none. Buffer view: 123 tokens, 16 left out. Recalled: turn 6 (0.555), turn 11 (0.306).

### Acceptance checks

| check                                                                        | result |
| ---------------------------------------------------------------------------- | ------ |
| Turn 3 answers delay 104 and INR 100 for ORD000266 from the remembered order | PASS   |
| Turn 11 names ORD000266 and Aarav after older turns are dropped              | PASS   |
| Turn 12 uses vector recall, names turn 6 and shows similarity 0.555          | PASS   |
| Buffer view never above 150 tokens (largest: 148 at turn 9)                  | PASS   |

### Which memory component supplied each answer

- **Turn 3: key facts.** The message has no order ID. The agent read `last_order_id` (ORD000266) from key facts, which was stored when turn 2 was processed, and passed it to the two order tools. The first trace entry has `action_input` ORD000266.
- **Turn 11: key facts.** The name (Aarav) and the order (ORD000266) came from the key-facts dict. By turn 11 the buffer view held only turns 8 to 10 (see the prompt for turn 11: the "Conversation so far" section starts with "The app freezes on the cart page."), and 14 stored entries were left out. Turn 1 and turn 2 were no longer in the view, so the buffer could not have supplied the answer.
- **Turn 12: vector memory.** `recall` ranked turn 6 first (0.555), ahead of turn 11 (0.306). Turn 6 was no longer in the buffer view (16 entries left out), so the answer could only come from the vector store.

### Things to note about the session

- `recall` always returns two turns, whatever their score. Many recalled turns are only loosely related (for example 0.045 at turn 3 and 0.13 at turn 8). They are only used for the answer when the customer asks about an earlier turn (rule 5).
- The mock LLM reads only the first context chunk. The conversation history and the extra memory chunks are in the prompt, but they do not change the mock's answer. For turns 3, 11 and 12 the agent chooses the order ID or the recalled turn in Python, and the mock quotes the chunk the agent built. A real LLM could use the extra context as well.
- The buffer view reached 145 and 148 tokens at turns 5 and 9, just under the limit of 150. The limit counts words, so it is an approximation of real model tokens.

## 4. The 8 scenarios

Each scenario starts with a fresh `Memory`.

| #   | message                           | tools called                                | delay (min) | compensation | answer ends with | result |
| --- | --------------------------------- | ------------------------------------------- | ----------- | ------------ | ---------------- | ------ |
| 1   | My order ORD000266 was very late. | get_order_details, check_delay_compensation | 104         | INR 100      | [P01]            | PASS   |
| 2   | My order ORD000047 was late.      | get_order_details, check_delay_compensation | 58          | INR 50       | [P01]            | PASS   |
| 3   | My order ORD000009 was late.      | get_order_details, check_delay_compensation | 30          | INR 50       | [P01]            | PASS   |
| 4   | My order ORD000001 was late.      | get_order_details, check_delay_compensation | 29          | INR 0        | [P01]            | PASS   |
| 5   | My order ORD000002 was late.      | get_order_details, check_delay_compensation | 8           | INR 0        | [P01]            | PASS   |
| 6   | ORD999999 never reached me        | get_order_details only                      | -           | -            | polite refusal   | PASS   |
| 7   | Where is ORD00026?                | none                                        | -           | -            | polite refusal   | PASS   |
| 8   | How long does a card refund take? | search_policy                               | -           | -            | [P02]            | PASS   |

Notes:

- Scenarios 3 and 4 sit on the boundary of the P01 rule. 30 minutes late gives INR 50 and 29 minutes gives INR 0.
- Scenario 6: `get_order_details` was called once and returned `{'error': 'Order ORD999999 was not found.'}`. The agent then answered "Sorry, I could not find order ORD999999. Please check the order ID and try again." and did not call `check_delay_compensation`.
- Scenario 7: ORD00026 has 5 digits, so rule 2 refused it and no tool was called.
- Scenario 8: `search_policy` returned P02 (0.722), P01 (0.379) and P05 (0.372). The answer cites [P02].
- The scenario messages for 2 to 5 are my own wording ("My order ORD... was late."). The brief only gave the order ID and the expected values.

## 5. Limitations

- The rules are regular expressions on words. A policy question that contains "late" (for example "What happens if my order is late?") with no order ID in memory is caught by rule 6 and the agent asks for an order ID, instead of searching the policies. A message with a valid order ID plus a policy question (for example "ORD000266 refund timeline") is handled by rule 3 and only gets the delay answer.

- `predict_refund_risk` exists in `src/tools.py` and works (ORD000266 gets probability 0.8471, flagged at the 0.2 threshold), but none of the agent's rules call it. The API endpoint `/predict-risk` calls `predict_one` directly, not this tool.

- Only these 12 turns and 8 scenarios were tested. They were written together with the rules, so passing them shows the rules do what they were written to do. It is not evidence that the agent handles customers in general.
- The category from `classify_ticket` is recorded for every message but only appears in the Thought text for rule 8. It does not change which tool is called.

## 6. Single agent or multi-agent

- I used a single agent: one loop, four tools and an ordered rule table. The rule table does the job a "router" agent would do, and everything is in one trace that is easy to read when a scenario fails.
- A multi-agent design would split this into, for example, an order agent (order and delay tools), a policy agent (retrieval) and a memory agent, with a coordinator that hands each message to one of them.
- That helps when the toolset becomes large, when each part needs different permissions (for example only one agent may issue refunds), or when parts can run in parallel.
- It costs more: extra prompts and hand-offs, more latency, and more places for a message to be routed wrongly. A failure then needs tracing across several agents.
- With 4 tools, a deterministic mock LLM and 8 rules, the split would add complexity without any benefit. I would move to several agents only if tools that change data (refund issuing, payments) were added and needed to be separated from read-only lookups.
