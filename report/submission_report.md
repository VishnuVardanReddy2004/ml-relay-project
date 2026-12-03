**# The Relay: LLM Reliability and Retrieval Experiment**



**## 1. What I built and why**

I built a Python research-answering pipeline over exactly three specified arXiv papers. It extracts and chunks papers, retrieves evidence, checks whether evidence is sufficient, calls Groq for an answer, and validates citations. The pipeline includes branching for abstention and error handling, a retrieval step, and a model API tool call. I measured a real Groq baseline and built a configurable stand-in for controlled load experiments.



**## 2. The real service and my stand-in**

The real service was Groq using my own account. The stand-in models latency, streaming, rate limits, overload slowdown and failures; it is not an LLM and does not reproduce Groq exactly.



\| Limit | Observed value | How found | Confidence |

\|---|---:|---|---|

\| RPM | 30 | Provider limit information | Medium–high |

\| TPM | 8,000 | Response headers and 429 response | High |

\| RPD | 1,000 | Response headers/provider information | High |

\| TPD | 200,000 | Account limit screenshot | Medium–high |

\| Requests in flight | Not verified | No confirmed published value | Low |

\| Limit response | HTTP 429 | Observed response | High |

\| Recovery | \`retry-after: 23s\` in one TPM rejection; actual recovery not measured | Response header; later success does not prove recovery at 23s | Low |



The stand-in uses rolling 60-second and 24-hour request windows, a configurable concurrency ceiling, HTTP 429 rejections, occasional HTTP 503 failures, slowdown under load and word-by-word SSE output. Its counters reset on restart. It has no TPM/TPD enforcement, real model generation or measured token cost. Excess concurrency is rejected rather than queued.



**## 3. Results**



Latency percentiles below use successful requests only. \`n\` is the number of successful requests with measured latency. Baseline is an uncontrolled real-service sample, not a controlled comparison with the stand-in.



\| Scenario / source | Requests | Duration / offered load | TTFT p50/p95/p99 ms (n) | Total p50/p95/p99 ms (n) |

\|---|---:|---|---|---|

\| Baseline / real | 22 | Not comparable | 1,431.70 / 5,073.99 / 12,490.68 (19) | 1,988.02 / 6,163.61 / 12,815.84 (19) |

\| Burst / stand-in | 24 | 2 × 12 simultaneous | 1,994.57 / 4,010.42 / 4,016.12 (10) | 2,961.95 / 4,973.60 / 4,985.04 (10) |

\| Sustained overload / stand-in | 30 | 2 × 28 s; 30/min | 1,003.32 / 1,020.13 / 1,020.59 (20) | 1,970.88 / 1,990.15 / 1,991.75 (20) |

\| Per-minute limit halved / stand-in | 20 | 7.81 s; 145.91/min short burst | Not measured | 517.70 / 534.31 / 534.90 (15) |

\| Steady / stand-in | 12 | 2 × 35.01 s; 8.57/min | 1,005.72 / 1,052.31 / 1,074.65 (12) | 1,974.52 / 2,025.19 / 2,043.73 (12) |

\| Daily budget exhausted / stand-in | 8 | 2.59 s; 162.23/min short burst | Not measured | 516.35 / 525.10 / 526.61 (5) |



\| Scenario | Success % | Rate-limited % | Timeout/given-up % | Retries/request | Peak queue | Tokens/answer | Cost/1,000 |

\|---|---:|---:|---:|---:|---|---|---|

\| Baseline | 86.4 | 4.5 | 0 confirmed | 0 | Not measured | 3,765.39 mean; 18 measured successful answers | Not measured |

\| Burst | 41.7 | 58.3 | 0 | 0 | No queue implemented; peak not instrumented | Not measured | Not measured |

\| Sustained overload | 66.7 | 33.3 | 0 | 0 | No queue implemented; peak not instrumented | Not measured | Not measured |

\| Per-minute limit halved | 75.0 | 25.0 | 0 | 0 | No queue implemented; peak not instrumented | Not measured | Not measured |

\| Steady | 100.0 | 0 | 0 | 0 | No queue implemented; peak not instrumented | Not measured | Not measured |

\| Daily budget exhausted | 62.5 | 37.5 | 0 | 0 | No queue implemented; peak not instrumented | Not measured | Not measured |



The baseline also had two errors (9.1%); these are not classified as confirmed timeouts. No timeout status was recorded. The stand-in load scenarios demonstrate rejection under pressure, not Groq's exact behaviour.



**### Answer quality: baseline manual review**

The CSV records 17 manually graded baseline attempts for the single-setting TF-IDF Top-8 evaluation: 10 correct, 3 wrong and 4 correctly refused. Of 13 answerable attempts, 10 were correct (76.9%); all 4 unanswerable attempts were correctly refused. Five of the 22 baseline requests have no answer grade and are excluded from this calculation. This is a small manually graded sample, not a general accuracy estimate.



**## 4. Where the time goes**

In the real baseline, median TTFT was 1,431.70 ms and median total time was 1,988.02 ms. The difference is time after the first token, including generation and request completion. Stand-in steady medians were 1,005.72 ms TTFT and 1,974.52 ms total. This rough post-implementation comparison is uncontrolled; the stand-in's TTFT is about 426 ms lower and it does not reproduce the real service's full behaviour.



**## 5. When a limit is hit**

The observed Groq TPM rejection returned HTTP 429 and \`retry-after: 23\`; one response reported 7,011 tokens used and 4,029 requested against an 8,000-token limit. I did not establish the exact recovery time. The stand-in returns 429 when its configured request or concurrency limits are reached. Its in-memory counters reset on restart.



**## Retrieval: quality versus cost**

I compared 16 configurations over 15 questions, with 30 retrieval timing repetitions per configuration/question. TF-IDF results:



\| Setting | Recall | Evidence pass | Retrieval p50/p95 ms |

\|---|---:|---:|---:|

\| Top-3 | 47.2% | 80.0% | 1.612 / 2.615 |

\| Top-5 | 54.9% | 80.0% | 1.582 / 2.524 |

\| Top-8 | 71.5% | 80.0% | 1.633 / 2.460 |



I chose TF-IDF Top-8 for higher measured recall at similar retrieval time. More passages also increase prompt size and can add irrelevant material. Hybrid Top-8 had the same recall and an 86.7% evidence-pass rate, but slower retrieval (12.136 ms p50).



A separate three-question generation pilot compared Top-3/5/8, 250-word chunks, no reranking. Correct-and-cited results were 2/3, 2/3 and 1/3 respectively; each setting correctly refused one unanswerable question. Top-8 had one rate-limited request, so its latency and token averages use only two successful requests.



\| Setting | Questions | Correct and cited | Wrong | Correct refusal | Mean tokens | TTFT p50/p95 ms | Total p50/p95 ms |

\|---|---:|---:|---:|---:|---:|---:|---:|

\| Top-3 | 3 | 2/3 | 0 | 1/3 | 1,809.33 | 1,371.52 / 1,499.21 | 2,023.01 / 2,125.37 |

\| Top-5 | 3 | 2/3 | 0 | 1/3 | 2,470.00 | 755.64 / 1,092.53 | 1,472.03 / 1,515.72 |

\| Top-8 | 3 | 1/3 | 0 | 1/3 | 3,501.00 | 1,966.39 / 2,527.53 | 2,133.60 / 2,548.58 |



All pilot settings used TF-IDF, 250-word chunks and no reranking. Percentages use all three questions; Top-8 latency and token statistics use two successful responses. This pilot is too small to establish a reliable answer-quality winner.



**## How this library will mislead a naive retriever**

1\. Similar terminology across papers can retrieve a passage from the wrong paper; verify the paper identity and page.

2\. Appendices and related-work sections can rank highly without answering the question; for example, Top-3 retrieval for the chunking question included appendix/related-work material.

3\. More passages can increase irrelevant context and prompt tokens; inspect evidence rather than assuming Top-8 is always better.



The evidence threshold was 0.1238. In the separate 15-question retrieval evidence set, 12 questions passed the evidence gate and 3 were refused. The threshold was explored on the same small set, not independently validated. Near the retrieval limit, the system should abstain rather than invent an answer.



**## 6. Retries**

In a stand-in-only experiment with 8 logical requests per strategy, no retry produced 5 successes and 3 rate limits. Immediate retry also produced 5 successes and 6 retries. Delayed retry produced 8 successes and 3 retries. This suggests immediate retries can add load while waiting can help after pressure clears; it does not establish Groq's recovery behaviour.



**## 7. What the person sees**

The user receives an answer with paper/page citations when evidence is sufficient. If retrieval provides insufficient evidence, the pipeline refuses before calling Groq. Invalid or missing citations are marked as an error. Citation validation checks citation presence and retrieved-page matching; it does not prove that a cited passage semantically supports every claim.



**## 8. What I'm unsure about, what I left out, what I learned**

I did not measure Groq concurrency limits, exact recovery time, cost per 1,000 answers or stand-in token usage. The stand-in has no TPM/TPD model, and its canned responses and in-memory counters differ from a production LLM service. The real baseline was not controlled. The Moshi v1 source archive was inspected, but v1/v2 PDF URLs returned identical bytes, so the exact PDF version could not be independently distinguished. Attention v7 and Dynamic Chunking v2 were hash-verified. I learned that retrieval recall, answer correctness and citation validity are separate measures.



**## Your feedback on Vaani**

Vaani's voice-AI positioning makes low-latency, natural turn-taking and multilingual interaction important. I would value clearer public technical reporting of latency distributions, speech-recognition quality, interruption handling and evaluation methodology, so developers can compare systems under reproducible conditions.



**## How I worked with the assistant**

I used the assistant to review the assignment requirements, debug implementation and tests, and audit the report against raw experiment files. Three useful prompts were: (1) asking it to map the brief into a requirement checklist, which made omissions visible; (2) asking it to inspect the request-level CSV schema and scenario counts, which caught reporting risks; and (3) asking it to reconcile the baseline answer grades with the separate three-question retrieval pilot, preventing an overstated quality comparison. The assistant initially treated the evaluation JSON as a list; I supplied the actual dictionary structure and corrected the inspection. I also rejected treating the draft as submission-ready before checking the raw data. I implemented and ran the pipeline, collected the measurements, reviewed answers and checked paper-version evidence. The results and manual grades are my work.
