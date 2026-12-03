# The Relay ? LLM Reliability and Retrieval Experiment

## 1. What I built and why

I built a Python pipeline that retrieves evidence from exactly three research papers, sends grounded questions to a hosted Groq model, validates citations, and records request-level latency, token usage and status. The pipeline includes retrieval, answer generation, a citation check, an evidence threshold, a local refusal path and a configurable stand-in service.

The goal was to study what happens when a small retrieval-augmented application depends on a rate-limited hosted model, and how a stand-in can approximate selected failure and latency behaviours without pretending to reproduce the provider's internal infrastructure.

## 2. The real service and my stand-in

**Real service:** Groq API, model `openai/gpt-oss-20b`. The observed/documented free-tier limits were 30 requests/minute, 1,000 requests/day, 8,000 tokens/minute and 200,000 tokens/day. RPM and daily limits were taken from the available account documentation; token limits were also observed in response headers and a 429 response. Confidence and evidence differ by limit, so these should not be treated as independently verified permanent guarantees.

A real 429 response reported an 8,000 TPM limit, 7,011 tokens used and 4,029 requested, with a retry-after value of approximately 23 seconds. A later successful request does not establish that the quota recovered exactly after 23 seconds. Actual recovery time and the provider's concurrency limit were not established.

**Stand-in:** The local service uses configurable delay, rolling request windows, a daily request window, a concurrency cap, injected 503 failures and word-by-word SSE output. It rejects excess concurrency rather than queueing it. Its default configuration uses a 0.5-second base delay, 30 RPM, 1,000 requests per rolling day, concurrency 5, a 2% injected failure rate and slowdown after three active requests.

The stand-in is not a model and returns canned responses. It does not model TPM or TPD, provider internals, or real token-based quota recovery. Its in-memory counters reset on restart. The steady stand-in median total time (1,974.52 ms, n=12) was close to the real baseline median (1,988.02 ms, n=19), but its median TTFT was lower (1,005.72 ms versus 1,431.70 ms). This is a post-implementation comparison, not proof that every delay parameter was independently calibrated. The real baseline was uncontrolled.

### Table 1. Observed limits and confidence

| Limit or behaviour | Value | How found | Confidence / caveat |
|---|---:|---|---|
| RPM | 30 | Account documentation | Medium-high; observed documentation |
| TPM | 8,000 | Response headers and 429 body | High for the observed response |
| RPD | 1,000 | Response headers / account documentation | High for observed account limit |
| TPD | 200,000 | Account documentation | Medium-high |
| Requests in flight | Not published / not verified | Not established | Unknown |
| Response on quota limit | HTTP 429 | Actual API response | High |
| Retry-after | About 23 seconds in one TPM rejection | 429 response | High for that response only |
| Actual recovery time | Not measured | No controlled recovery experiment | Unknown |

## 3. Results

The raw request-level file is `results/results.csv` (116 rows). It contains one row per recorded request and the required request-level fields. It has 0 duplicate request IDs. Some fields are blank where the value was not measured or available; they were not imputed.

### Table 2a. Load scenarios and latency

Percentiles below are calculated from successful requests with measured timings. Sample counts are shown. The baseline is real Groq; the other scenarios are stand-in tests.

| Scenario | Source | Requests | Duration / offered load | TTFT p50 / p95 / p99 ms (n) | Total p50 / p95 / p99 ms (n) |
|---|---|---:|---|---|---|
| Baseline | Real | 22 | Uncontrolled; duration/rate not comparable | 1,431.70 / 5,073.99 / 12,490.68 (19) | 1,988.02 / 6,163.61 / 12,815.84 (19) |
| Burst | Stand-in | 24 | 2 ? 12 simultaneous | 1,994.57 / 4,010.42 / 4,016.12 (10) | 2,961.95 / 4,973.60 / 4,985.04 (10) |
| Sustained overload | Stand-in | 30 | 2 ? 15; 28.0 s per run; 30 requests/minute | 1,003.32 / 1,020.13 / 1,020.59 (20) | 1,970.88 / 1,990.15 / 1,991.75 (20) |
| Steady | Stand-in | 12 | 2 ? 6; 35.01 s per run; 8.57 requests/minute | 1,005.72 / 1,052.31 / 1,074.65 (12) | 1,974.52 / 2,025.19 / 2,043.73 (12) |
| Per-minute limit halved | Stand-in | 20 | 7.81 s; 145.91 requests/minute (short burst) | Not measured | 517.70 / 534.31 / 534.90 (15) |
| Daily budget exhausted | Stand-in | 8 | 2.59 s; 162.23 requests/minute (short burst) | Not measured | 516.35 / 525.10 / 526.61 (5) |

The two halved-limit and daily-budget tests are short bursts; their offered rates must not be interpreted as sustainable rates. Burst dispatch was simultaneous, so a conventional offered rate is not meaningful.

### Table 2b. Outcomes and operational measurements

| Scenario | Succeeded | Rate-limited | Failed / error | Retries per request | Peak queue | Tokens / answer | Cost / 1,000 answers |
|---|---:|---:|---:|---:|---|---|---|
| Baseline (real) | 86.4% | 4.5% | 9.1% | 0 | Not measured | Mean 3,765.39 across 18 measured successful real answers in the earlier request audit; incomplete coverage | Not measured |
| Burst (stand-in) | 41.7% | 58.3% | 0% | 0 | Not measured; stand-in rejects rather than queues | Not measured | Not measured |
| Sustained overload (stand-in) | 66.7% | 33.3% | 0% | 0 | Not measured; stand-in rejects rather than queues | Not measured | Not measured |
| Steady (stand-in) | 100% | 0% | 0% | 0 | Not measured | Not measured | Not measured |
| Per-minute limit halved (stand-in) | 75% | 25% | 0% | 0 | Not measured | Not measured | Not measured |
| Daily budget exhausted (stand-in) | 62.5% | 37.5% | 0% | 0 | Not measured | Not measured | Not measured |

The two real baseline errors are recorded as errors; they are not re-labelled as timeouts because the evidence does not establish that they were timeouts. The stand-in has no queue, so peak queue length is not applicable to its rejection design and was not measured. Token usage and cost for the stand-in were not measured.

### Answer quality: 15-question manual review

A separate manual review covers 15 self-written questions using the TF-IDF Top-8 retrieval setting. Results: 10 correct, 2 wrong and 3 correctly refused. On the 12 answerable questions, 10 were correct (83.3%). All 3 unanswerable questions were correctly refused. The two incorrect answers concerned the role of the audio language model and the distinction between semantic and acoustic tokens in Mimi.

Token counts matched 14 of the 15 reviewed request IDs. Across those 14 records, average input usage was 3,047.71 tokens, average output usage was 769.14 tokens, and average total usage was 3,816.86 tokens per answer. Q01's reviewed request ID has no matching row in `results.csv`; it is excluded from token averages. These are measured averages for the matched sample, not estimates for all 15 questions.

## 4. Where the time goes

In the real baseline, median TTFT was 1,431.70 ms and median total time was 1,988.02 ms (19 successful requests with measured timing). In the steady stand-in, median TTFT was 1,005.72 ms and median total time was 1,974.52 ms (12 requests). The stand-in's median TTFT is approximately 426 ms lower than the real baseline, while median total times are close. The samples are small and the real baseline was uncontrolled, so this is a descriptive comparison, not a controlled causal attribution.

Retrieval itself was much faster than generation in the local timing experiment. For TF-IDF Top-8, retrieval p50 was 1.633 ms and p95 was 2.460 ms. These timings exclude the hosted model call.

## 5. When a limit is hit

The real TPM rejection returned HTTP 429 and a retry-after value of about 23 seconds. The request was rejected because the reported token use plus requested tokens exceeded the 8,000 TPM limit. A later success does not prove the exact recovery interval.

A separate stand-in retry experiment compared eight logical requests:
- No retry: 5/8 succeeded; 3 ended rate-limited.
- Immediate retry (50 ms): 5/8 succeeded; the same 3 remained rate-limited after six extra attempts.
- Delayed retry (3 seconds): 8/8 succeeded with three retries.

This is evidence about the stand-in only. It does not establish that Groq recovers after three seconds or that the same retry policy is optimal for Groq. Immediate retries increased attempt load without improving success in this experiment.

## Retrieval: quality versus cost

The retrieval experiment evaluated 16 configurations against 15 questions, with 30 timing repetitions per question/configuration (7,200 retrieval timings). Representative results:

| Setting | Passages fetched | Recall | Evidence pass | Retrieval p50 / p95 ms |
|---|---:|---:|---:|---:|
| TF-IDF Top-3 | 3 | 47.2% | 80.0% | 1.612 / 2.615 |
| TF-IDF Top-5 | 5 | 54.9% | 80.0% | 1.582 / 2.524 |
| TF-IDF Top-8 | 8 | 71.5% | 80.0% | 1.633 / 2.460 |
| Hybrid Top-8 | 8 | 71.5% | 86.7% | 12.136 / 13.517 |

TF-IDF Top-8 was selected for the 15-question answer review because it achieved 71.5% recall with low local retrieval latency. Hybrid Top-8 had the same recall and a higher evidence-pass rate, but was slower in this implementation. The choice is a measured trade-off, not proof that TF-IDF is universally better.

The evidence threshold (0.1238) is exploratory and was assessed on the same question set used during exploration. It is not independently validated and a retrieval score does not prove semantic support. When evidence falls below the threshold, the pipeline refuses locally rather than sending an unsupported question to Groq.

### Retrieval answer-quality pilot across settings

The separate answer-generation pilot covered only Q01, Q09 and Q10 across Top-3, Top-5 and Top-8. Q01 and Q09 were answerable; Q10 was unanswerable. Top-3 and Top-5 each had two correct answerable responses and one correct refusal. In Top-8, Q01 was correct and Q10 was correctly refused, while Q09 was rate-limited in that pilot. This pilot is too small to establish robust comparative answer-quality percentages or citation-support accuracy. The 15-question manual review above is Top-8 only.

## How this library will mislead a naive retriever

1. **Lexical overlap can hide conceptual differences.** A question about dynamic chunking can retrieve pages discussing sparsity or mixture-of-experts because they share terms. Example: ?How does H-Net's routing module determine chunk boundaries?? A passage about MoE sparsity is related but does not answer the routing question.
2. **Appendices and related-work sections can look highly relevant.** Example: ?What benefits do the authors report for dynamic chunking?? A result from a related-work table may describe another architecture rather than H-Net's own results.
3. **More passages can add repetition and distractors.** Example: ?What is the role of semantic tokens in Mimi?? Additional passages can mix earlier non-causal semantic-token approaches with Mimi's causal streaming design. Retrieval must distinguish the paper's prior-work discussion from its own method.

## 6. Retries

The stand-in retry experiment suggests that immediate retries can amplify load and fail to improve success, while a delayed retry can succeed after the simulated limit clears. This does not prove the same timing or recovery behaviour for the real provider. A production policy should respect provider retry guidance, apply bounded attempts and backoff, and avoid retrying non-retryable failures blindly.

## 7. What the person sees

The application retrieves passages, sends a grounded request when sufficient evidence is available, and checks citation references against retrieved paper/page labels. If evidence is insufficient, it skips the Groq call and returns a local refusal. A missing or invalid citation causes the request to be marked as an error.

The citation check verifies that citations refer to retrieved paper/page labels. It does not establish that the cited passage semantically supports every statement. The manual answer review is therefore separate from citation-format validation.

## 8. What I'm unsure about, what I left out, what I learned

- The exact recovery time after a real Groq quota rejection was not measured.
- The provider's maximum in-flight concurrency was not established.
- The stand-in does not simulate TPM/TPD, real model behaviour, provider internals or a queue.
- Peak queue length, stand-in token usage and cost per 1,000 answers were not measured.
- Some real request records lack token or TTFT measurements; blanks are preserved.
- The answer-quality review is manual. The 15-question review covers one retrieval setting; the three-setting answer pilot is only three questions.
- The evidence threshold was not tested on an independent validation set.
- The Moshi paper PDF version has a verification ambiguity: the v1 source archive was inspected, but the arXiv v1 and v2 PDF URLs returned identical bytes, so the local PDF cannot be independently distinguished by hash.
- The project taught me to separate retrieval metrics, citation checks, answer correctness, provider limits and stand-in behaviour rather than treating them as one measure of reliability.

## Your feedback on Vaani

The assignment encouraged a useful engineering exercise: make reliability claims from observed evidence, retain raw request-level measurements, and state what a stand-in does not reproduce. The exercise also made clear that evaluation quality depends on keeping retrieval quality, answer quality and operational reliability distinct.

## How I worked with the assistant

I used the assistant to help inspect test output, reason about experiment coverage, review paper passages, identify missing measurements and draft report language. I ran the code, experiments and commands locally, inspected the results, and retained the raw files. The final decisions and interpretation should be checked against the actual code and records before submission.

Three prompts that materially shaped the work:
1. I asked for a requirement-by-requirement audit rather than a general statement that the project was complete. This kept missing measurements and limitations visible.
2. I asked to verify the paper versions and the exact claims against paper pages. This exposed the Moshi PDF-version ambiguity and helped correct the semantic/acoustic-token interpretation.
3. I asked to review all 15 questions and match the manual grades to request-level token records. This produced a separate 15-question review and identified the unmatched Q01 request ID.

One assistant limitation I caught: an earlier answer-quality pilot with three questions could not satisfy the separate requirement for at least 15 self-written questions. I insisted on checking the full question set and grading it separately. I also required that the missing Q01 token record remain missing rather than being estimated.

I overruled any suggestion to call the project complete before the raw data, report tables, limitations and submission files had been checked. The implementation, local experiments, manual grading decisions and final verification remain my work.
