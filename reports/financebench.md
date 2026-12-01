# FinanceBench evaluation

- **Questions:** all 150 questions of the FinanceBench open-source set
  ([patronus-ai/financebench](https://github.com/patronus-ai/financebench)).
- **Corpus:** all 84 referenced filings (10-K, 10-Q, 8-K, earnings releases) in **one shared
  index** — 35,293 chunks. Questions are *not* given the gold document.
- **Metric:** a retrieved chunk is relevant when it comes from the gold filing and spans an
  annotated evidence page (FinanceBench pages are 0-based; FinSight cites 1-based PDF pages).
  Scored on the 6 chunks passed to the LLM.
- **Models:** `BAAI/bge-small-en-v1.5` embeddings, `Xenova/ms-marco-MiniLM-L-6-v2` reranker
  (both ONNX via FastEmbed), embedded Qdrant.
- **Hardware:** laptop CPU (Intel i7-13800H). Latency includes query embedding, filtering,
  fusion and reranking (not generation).
- **Reproduce:** see the *Evaluation* section of the README (`finsight eval --dataset financebench`).

## Retrieval ablation

| Configuration | Evidence Hit@6 | Evidence Recall@6 | MRR | Right filing@6 | p50 latency (ms) | p95 latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `dense` | 40.7% | 37.3% | 0.251 | 89.3% | 55 | 60 |
| `bm25` | 21.3% | 21.0% | 0.147 | 73.3% | 18 | 33 |
| `hybrid` | 39.3% | 36.3% | 0.227 | 87.3% | 77 | 99 |
| `dense+filters` | 52.0% | 48.3% | 0.347 | 96.0% | 331 | 369 |
| `hybrid+filters` | 51.3% | 45.3% | 0.302 | 96.0% | 383 | 438 |
| `hybrid+filters+rerank` | 48.0% | 44.0% | 0.299 | 96.0% | 1,485 | 1,719 |
| `hybrid+filters+statements` | 58.7% | 53.7% | 0.315 | 96.0% | 438 | 486 |
| `full` | 60.0% | 55.0% | 0.320 | 96.7% | 1,561 | 1,873 |

Configurations: `filters` = company / fiscal-year detection with metadata filtering and
comparison decomposition; `rerank` = cross-encoder over the top 30 fused candidates;
`statements` = reserved context slots for the primary financial statement a line-item question
needs; `full` = everything (the default pipeline).

## Evidence Hit@6 by question type

| Configuration | metrics-generated (n=50) | domain-relevant (n=50) | novel-generated (n=50) |
|---|---:|---:|---:|
| `dense` | 44.0% | 28.0% | 50.0% |
| `bm25` | 6.0% | 18.0% | 40.0% |
| `hybrid` | 40.0% | 24.0% | 54.0% |
| `dense+filters` | 68.0% | 36.0% | 52.0% |
| `hybrid+filters` | 62.0% | 40.0% | 52.0% |
| `hybrid+filters+rerank` | 50.0% | 44.0% | 50.0% |
| `hybrid+filters+statements` | 74.0% | 48.0% | 54.0% |
| `full` | 76.0% | 54.0% | 50.0% |

## Question-level changes

- Statement routing vs. `hybrid+filters`: **fixed 12** questions, broke 1.
- Cross-encoder reranking vs. `hybrid+filters`: fixed 11, **broke 16** (mostly line-item questions
  whose evidence is a numeric table).

## Notes

- Embedded Qdrant evaluates payload filters in Python (~0.3 s at 35k points), which dominates the
  latency of the filtered configurations; the Qdrant server (`docker compose`) uses payload indexes.
- Results are deterministic: re-running the ladder reproduced every number above exactly.

## End-to-end answers (`full` pipeline + `qwen2.5:3b`, local CPU)

| Numeric match* | Numeric sentences cited | Abstained | Token F1 | p50 latency | p95 latency |
|---:|---:|---:|---:|---:|---:|
| 23.1% (27/117) | 76.4% | 38.0% (57/150) | 15.6% | 6.3 s | 27.3 s |

- The evidence was retrieved for 71 of the 117 numeric questions. The model reported the right
  figure for 19 of those and declined to answer 21.
- Abstention policy: a fixed reranker threshold (0.02) skipped the LLM on 18 questions, 10 of
  which had the evidence in context. For questions routed to specific filings, the LLM now
  decides. This cut abstentions where the evidence was in context from 32 to 27; numeric match
  stayed at 23.1%.
- \* Automatic, lenient metric (the answer contains the reference figure, unit-aware). It is not
  comparable to the human-graded correctness reported in the FinanceBench paper.
