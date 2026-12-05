# Padhai evaluation results

Run on 2026-12-02 with `python eval/run_eval.py`. 15 questions: 13 from the syllabus, 2 deliberately off-syllabus.

## A. Retrieval (BM25 only, no LLM)

**Hit@1: 10/13 (77%)**, **Hit@4: 13/13 (100%)** (a gold source is in the top 4 chunks the agent sees per search), **MRR@10: 0.87**.

Gold sources are the pages the study guide lists for that topic. The gold lists are generous (any of several relevant pages counts), so treat these as an optimistic sanity check, not a benchmark.

| Question | Rank of first gold source |
|---|---|
| What chunk size and overlap does the course recommend for recursive splitting? | 1 |
| What are the two stages of a RAG pipeline? | 1 |
| What does the faithfulness metric measure in Ragas? | 1 |
| How does LoRA reduce the number of trainable parameters? | 1 |
| What is RLHF and why is a reward model needed? | 1 |
| What is the difference between direct and indirect prompt injection? | 1 |
| What is excessive agency in LLM applications and how can it be mitigated? | 1 |
| What three primitives does an MCP server expose? | 1 |
| What is the ReAct pattern for agents? | 2 |
| How does HNSW speed up nearest neighbour search? | 3 |
| What is HyDE in advanced RAG? | 1 |
| What does the attention mechanism in a transformer do? | 1 |
| What is temperature when sampling from an LLM? | 2 |

## B. Full agent (Pydantic AI + Groq), run 1

- Runs completed without error: **12/15 (80%)**
- Citation validity (quote re-found verbatim in its chunk): **19/19 (100%)**
- In-syllabus questions answered with a verified citation: **10/10 (100%)**
- Answer cited an expected gold source: **10/10 (100%)**
- Off-syllabus questions honestly refused: **2/2 (100%)**
- Runs where the grounding validator forced at least one retry (ModelRetry): **0/12 (0%)**
- Average searches per question: **1.6**

| Question | In course? | Citations (valid) | Gold cited | Retries | Searches | Time |
|---|---|---|---|---|---|---|
| What chunk size and overlap does the course recommend for recursive splitting? | yes | 2 (2) | yes | 0 | 3 | 78.0s |
| What are the two stages of a RAG pipeline? | error: UnexpectedModelBehavior: Exceeded maximum output retries (3) | | | | | 89.0s |
| What does the faithfulness metric measure in Ragas? | yes | 1 (1) | yes | 0 | 1 | 1.8s |
| How does LoRA reduce the number of trainable parameters? | yes | 1 (1) | yes | 0 | 1 | 56.6s |
| What is RLHF and why is a reward model needed? | yes | 2 (2) | yes | 0 | 1 | 7.4s |
| What is the difference between direct and indirect prompt injection? | yes | 2 (2) | yes | 0 | 1 | 35.3s |
| What is excessive agency in LLM applications and how can it be mitigated? | error: UsageLimitExceeded: The next request would exceed the reques | | | | | 94.8s |
| What three primitives does an MCP server expose? | error: UnexpectedModelBehavior: Tool 'json' exceeded max retries co | | | | | 99.8s |
| What is the ReAct pattern for agents? | yes | 3 (3) | yes | 0 | 2 | 63.2s |
| How does HNSW speed up nearest neighbour search? | yes | 2 (2) | yes | 0 | 2 | 33.5s |
| What is HyDE in advanced RAG? | yes | 2 (2) | yes | 0 | 3 | 45.1s |
| What does the attention mechanism in a transformer do? | yes | 2 (2) | yes | 0 | 1 | 4.0s |
| What is temperature when sampling from an LLM? | yes | 2 (2) | yes | 0 | 2 | 22.4s |
| Who won the 2022 FIFA World Cup? | no | 0 (0) | - | 0 | 1 | 47.9s |
| What is the recipe for paneer butter masala? | no | 0 (0) | - | 0 | 1 | 2.4s |

Note: citation validity is ~100% by design, because an answer with a bad quote is sent back to the model (ModelRetry) and never returned. The interesting numbers are how often that retry was needed and whether the right source was found.

## B2. Second run (same day, quota-starved)

After raising the retry budgets (output retries 3 to 4, request limit 7 to 10) I ran the agent part again. By then the shared
Groq key had nearly used up its **daily** free-tier quota (200,000 tokens per day per model) on all three models, so several
runs failed with HTTP 429 "tokens per day" errors. These are recorded honestly rather than re-run until they pass. `eval/results.json` holds this run's raw data.

- Runs completed without error: **9/15 (60%)**
- Citation validity (quote re-found verbatim in its chunk): **13/13 (100%)**
- In-syllabus questions answered with a verified citation: **7/7 (100%)**
- Answer cited an expected gold source: **7/7 (100%)**
- Off-syllabus questions honestly refused: **2/2 (100%)**
- Runs where the grounding validator forced at least one retry (ModelRetry): **0/9 (0%)**
- Average searches per question: **1.0**

| Question | In course? | Citations (valid) | Gold cited | Retries | Searches | Time |
|---|---|---|---|---|---|---|
| What chunk size and overlap does the course recommend for recursive splitting? | error: UnexpectedModelBehavior: Exceeded maximum output retries (4) | | | | | 76.1s |
| What are the two stages of a RAG pipeline? | yes | 3 (3) | yes | 0 | 1 | 21.2s |
| What does the faithfulness metric measure in Ragas? | error: FallbackExceptionGroup: All models from FallbackModel failed | | | | | 19.1s |
| How does LoRA reduce the number of trainable parameters? | yes | 1 (1) | yes | 0 | 1 | 2.2s |
| What is RLHF and why is a reward model needed? | error: FallbackExceptionGroup: All models from FallbackModel failed | | | | | 15.7s |
| What is the difference between direct and indirect prompt injection? | yes | 2 (2) | yes | 0 | 1 | 44.8s |
| What is excessive agency in LLM applications and how can it be mitigated? | error: UsageLimitExceeded: The next request would exceed the reques | | | | | 256.6s |
| What three primitives does an MCP server expose? | error: FallbackExceptionGroup: All models from FallbackModel failed | | | | | 1.1s |
| What is the ReAct pattern for agents? | yes | 3 (3) | yes | 0 | 1 | 2.6s |
| How does HNSW speed up nearest neighbour search? | yes | 1 (1) | yes | 0 | 1 | 2.5s |
| What is HyDE in advanced RAG? | error: UsageLimitExceeded: The next request would exceed the reques | | | | | 225.6s |
| What does the attention mechanism in a transformer do? | yes | 2 (2) | yes | 0 | 1 | 2.2s |
| What is temperature when sampling from an LLM? | yes | 1 (1) | yes | 0 | 1 | 54.9s |
| Who won the 2022 FIFA World Cup? | no | 0 (0) | - | 0 | 1 | 8.9s |
| What is the recipe for paneer butter masala? | no | 0 (0) | - | 0 | 1 | 3.1s |

**Reading the two runs together:** every answer that *was* returned had 100% verified citations, cited an expected source,
and both off-syllabus questions were refused. The failures are about the free API quota and run length
(`UsageLimitExceeded`, `Exceeded maximum output retries`), not about unverified answers getting through. When the
validator cannot get valid citations, the app shows an error instead of an unchecked answer.
