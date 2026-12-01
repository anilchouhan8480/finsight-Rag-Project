# Demo-set evaluation

- **Questions:** [`data/eval/demo_questions.jsonl`](../data/eval/demo_questions.jsonl) — 10 questions
  written and hand-verified against the filings (figures and evidence pages checked manually).
- **Corpus:** the demo index — the two latest 10-Ks of Apple, Microsoft and NVIDIA from SEC EDGAR
  (6 filings, 1,582 chunks).
- **Reproduce:** `finsight edgar AAPL MSFT NVDA --count 2`, then
  `finsight eval --dataset data/eval/demo_questions.jsonl` (add `--configs full --generate` with an
  LLM configured for the answer metrics).

## Retrieval ablation

| Configuration | Evidence Hit@6 | Evidence Recall@6 | MRR | Right filing@6 | p50 latency (ms) |
|---|---:|---:|---:|---:|---:|
| `dense` | 90.0% | 60.0% | 0.678 | 100.0% | 9 |
| `bm25` | 70.0% | 45.0% | 0.323 | 100.0% | 2 |
| `hybrid` | 90.0% | 60.0% | 0.770 | 100.0% | 10 |
| `dense+filters` | 90.0% | 60.0% | 0.720 | 100.0% | 25 |
| `hybrid+filters` | 100.0% | 80.0% | 0.787 | 100.0% | 26 |
| `hybrid+filters+rerank` | 80.0% | 55.0% | 0.750 | 100.0% | 1,002 |
| `hybrid+filters+statements` | 100.0% | 70.0% | 0.787 | 100.0% | 51 |
| `full` | 100.0% | 70.0% | 0.783 | 100.0% | 977 |

## Answers with a local 3B model

Full pipeline + `qwen2.5:3b` (Ollama, laptop CPU):

| Numeric match | Numeric sentences cited | Abstained | p50 latency | p95 latency |
|---:|---:|---:|---:|---:|
| 100% (10/10) | 100% | 0% | 1.7 s | 4.1 s |

Example answer (verbatim): "[3] Microsoft Cloud revenue in fiscal year 2026 was $214.4 billion.
[3] Revenue growth in Microsoft Cloud was 27% from fiscal year 2025 to 2026. [2]"
