# RAG Evaluation Framework

Offline evaluation for retrieval quality, end-to-end RAG answers, and latency. Lives in **`eval/`** separate from production API code.

## Layout

```
eval/
  dataset/           # Benchmark JSON + schema
  metrics/           # precision@k, recall@k, MRR, nDCG, hit-rate, faithfulness, latency
  pipeline/          # Hybrid retrieval + answer generation (mirrors chat)
  runners/           # Orchestration → JSON reports
  reports/           # Generated results (gitignored)
  run.py             # CLI entrypoint
```

## Quick start

1. **Ingest** at least one PDF and note its `document_id` from the library API or DB.
2. **Label** cases in `eval/dataset/example.json` (or copy to `my_benchmark.json`):
   - `document_ids`: scope search to those PDFs
   - `relevant_chunk_ids`: gold chunks (best) — get ids from Supabase/SQLite `chunks` table
   - Or `relevant_document_ids` for weaker document-level hit-rate / precision
   - `reference_answer`: optional gold text for generation judging
3. **Run** from `backend/` (loads `.env`):

```bash
cd backend

# Retrieval only (no answer LLM — cheaper)
python run_eval.py --mode retrieval --dataset ../eval/dataset/my_benchmark.json

# Full RAG + faithfulness / hallucination proxy (uses completion API)
python run_eval.py --mode rag --dataset ../eval/dataset/my_benchmark.json

# Latency p50/p95 per stage
python run_eval.py --mode latency --dataset ../eval/dataset/my_benchmark.json

# All three
python run_eval.py --mode all --dataset ../eval/dataset/my_benchmark.json

# With reranker (production-like, slower)
python run_eval.py --mode retrieval --rerank
```

Note: there must be a **space** after `--dataset` (not `--dataset../...`).

Reports are written to `eval/reports/*.json`.

## Metrics

### Retrieval (`metrics/retrieval.py`)

| Metric | Description |
|--------|-------------|
| `precision@k` | Relevant chunks in top-k ÷ k |
| `recall@k` | Relevant found in top-k ÷ \|relevant\| (chunk labels only) |
| `hit_rate@k` | % queries with ≥1 relevant in top-k (success@k) |
| `mrr` | Mean reciprocal rank of first relevant hit |
| `ndcg@k` | Normalized DCG; optional `chunk_relevance_grades` per case |

**Document-level labels:** use `relevant_document_ids` when chunk ids are unknown. Reports `precision@k`, `hit_rate@k`, `mrr` by document; recall@k is omitted (needs full chunk inventory).

### Generation (`metrics/generation.py`)

| Metric | Description |
|--------|-------------|
| `faithfulness` | LLM judge: claims supported by retrieved context (0–1) |
| `answer_relevance` | LLM judge: answer addresses the question (0–1) |
| `hallucination_rate` | `1 - faithfulness` (population mean in aggregate) |

### Latency (`metrics/latency.py`)

Per-stage: `embed_ms`, `vector_search_ms`, `keyword_search_ms`, `merge_tune_ms`, `rerank_ms`, `llm_answer_ms`, `total_ms` — mean, p50, p95.

## Dataset format

See `eval/dataset/schema.json`. Minimal case:

```json
{
  "id": "q001",
  "question": "How does batching reduce latency?",
  "document_ids": ["<ingested-document-uuid>"],
  "relevant_chunk_ids": ["<chunk-uuid-1>", "<chunk-uuid-2>"],
  "reference_answer": "Optional gold answer.",
  "tags": ["performance"]
}
```

## Interview talking point

> “We maintain a golden QA set with labeled chunk ids. Offline runs report Precision@5, MRR, hit-rate, faithfulness, and p95 latency per pipeline stage. Reranker and chunk size changes are regression-checked against baseline JSON in `eval/reports/`.”

## Unit tests

```bash
cd backend && pytest tests/test_eval_metrics.py -v
```

Tests pure metric math (no API keys).
