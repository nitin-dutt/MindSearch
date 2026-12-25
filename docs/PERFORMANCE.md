# Performance and observability

Load tests (time to first token, throughput under concurrent requests) and the metrics dashboard. Back to the [README](../README.md).

## Concurrency and load

**Current default** (Qwen3.5-4B, CUDA graphs, re-ranker on the GPU): see the speed table in [Generator upgrade](EVALUATION.md#generator-upgrade-qwen35-4b-2026-11-19); at 20 users the first word now arrives in 6.5-7.2 s (p50) and throughput is about 2 requests/s. The measurements below were taken with Qwen2.5-7B and the CPU re-ranker.

**The default (graph) preset, before and after scoring the pool once (PERF-01, 2026-11-17).** With graph hops on, the search pool used to be scored by the cross-encoder twice per question; it is now scored once and the scores are reused. Same machine, same 107-passage corpus, runs in the order before, after, before, after (`RERANK_ONCE=0` switches the old behaviour back on for the test):

| Simulated users | Time to first token p50 | p95 | Requests/s |
| :---: | :---: | :---: | :---: |
| 1 | 856 ms -> **608-618 ms** | 980 -> 711-811 ms | 0.73 -> 0.86 |
| 10 | 6.9 s -> **3.6-3.9 s** | 10.8 -> 5.6-7.8 s | 0.87 -> 1.22-1.37 |
| 20 | 20.1 s -> **12.2-12.4 s** | 24.9 -> **17.2 s** | 0.79 -> 1.10-1.12 |

Retrieval quality is unchanged (HotpotQA both passages in context 0.88). This is the setting users get by default, so these, not the dense-preset numbers below, describe today's latency. The bottleneck at 20 users was CPU work in retrieval (11.5 s server-side p50); running the re-ranker on the GPU (now the default) removed it, see [Generator upgrade](EVALUATION.md#generator-upgrade-qwen35-4b-2026-11-19). Note that '20 users' here means 20 requests in flight at once, each user asking again as soon as an answer ends; real users who stop to read put far less load on the server.

Measured with `python -m loadtest.chat_load` (closed-loop simulated users, each sending 4 chat requests; SQuAD questions over an 87-chunk index; Qwen2.5-7B-AWQ on vLLM; RTX 5070 Laptop 8 GB, Ryzen 9 8940HX). Raw results are in `backend/loadtest/results/`. Each cell is **p95 time-to-first-token / throughput**.

| Users | Before: retrieval blocked the event loop | Retrieval in a capped thread pool (INF-02) | Thread pool + "fast" preset (10 candidates, dynamic context, no graph) |
| :--- | :---: | :---: | :---: |
| 1 | 963 ms / 0.99 req/s | 663 ms / 1.18 req/s | **322 ms / 1.62 req/s** |
| 5 | 3,432 ms / 1.65 req/s | 2,523 ms / 2.02 req/s | **893 ms / 4.62 req/s** |
| 10 | 7,084 ms / 1.38 req/s | 4,098 ms / 2.01 req/s | **1,729 ms / 6.24 req/s** |
| 20 | 35,249 ms / 1.15 req/s | 8,195 ms / 2.25 req/s | **3,006 ms / 5.39 req/s** |

A trivial `/healthz` endpoint is probed every 100 ms during each run. Its slowest answer shows whether the server is frozen: **549 / 1,103 / 4,537 / 6,710 ms** before (at 1 / 5 / 10 / 20 users) versus **4 / 19 / 43 / 47 ms** with the thread pool.

What this does and does not show:
- **Before the fix, throughput fell as users were added** (1.65 to 1.15 req/s) because every retrieval froze the server's event loop. Retrieval now runs in worker threads (`RETRIEVAL_WORKERS`, default 4), and the artificial 10 ms sleep per streamed token was removed.
- **Median time-to-first-token is not always better with the thread pool alone** (for example 6.6 s vs 2.4 s at 20 users): the old server was unfair, letting some requests through quickly while others stalled for tens of seconds. Requests now wait in line. The tail (p95) is much better in every row.
- **The remaining limit is CPU, not threads.** One retrieval already uses all cores, so more workers add little throughput; making each retrieval cheaper (the "fast" preset) is what raises it. That preset skips the knowledge graph, which showed no benefit on single-hop SQuAD. Select a preset with `PIPELINE_PRESET` (default `hybrid_graph_chunks`: hybrid retrieval plus graph-guided passage hops; see Multi-hop retrieval below). The load-test numbers above were measured with the dense presets.
- **Ingestion is idempotent:** uploading the same document twice, or a task retry after a partial failure, overwrites instead of duplicating (deterministic document and chunk ids).

## Observability

The API (`/metrics`), the ingestion worker (port 9100) and vLLM are scraped by Prometheus every 5 seconds, and Grafana starts with the data source and the **MindSearch overview** dashboard already loaded (`grafana/provisioning`, `grafana/dashboards`; no clicking). Open `http://localhost:3000` (user `admin`, password from `GRAFANA_ADMIN_PASSWORD`, default `admin`; the port is bound to this machine only).

![MindSearch Grafana dashboard under load](images/grafana-overview.jpg)

What the pipeline metrics (`backend/metrics.py`) record:

| Metric | What it tells you |
| :--- | :--- |
| `mindsearch_stage_seconds{stage}` | Time in each stage of a chat request: `rewrite`, `embed_query`, `vector_search`, `decrypt`, `rerank`, `graph`, `retrieve_total`, `generation` |
| `mindsearch_time_to_first_token_seconds` | From the request arriving to the first word being ready |
| `mindsearch_chat_requests_total{outcome}` | How requests end: `answered`, `abstained_model`, `refused_gate`, `no_context`, `failed` (HTTP 503), `interrupted` |
| `mindsearch_decrypt_failures_total`, `mindsearch_invalid_citations_total` | Integrity and citation problems (should stay at 0) |
| `mindsearch_ingest_documents_total{status}`, `..._chunks_total`, `..._seconds`, `mindsearch_kg_chunks_failed_total` | Worker: documents done / failed / retried, chunks written, time per document, graph extraction failures |
| `mindsearch_ocr_pages_total{result}`, `mindsearch_ocr_page_seconds` | OCR: scanned pages read, unreadable or skipped, and seconds per page |
| `mindsearch_rewrite_retries_total{result}`, `mindsearch_rewrite_failures_total{reason}` | Follow-ups searched again with a rewrite; rewrites that failed (the request then fails with HTTP 503) |
| `mindsearch_agent_plans_total{result}`, `mindsearch_agent_queries_total` | Agent strategy only: search plans used or failed, and searches run |

Labels are a small fixed set (never a user, query or document id), so the number of time series cannot grow with traffic and nothing sensitive leaks into metrics. `python grafana/build_dashboard.py` regenerates the dashboard JSON from one-line panel definitions.

**What it showed on the first real run** (default preset, 1 to 10 concurrent simulated users, one machine): the model and the vector search are not the bottleneck. Averaged over the run, a request spent about 0.14 s embedding the question, 0.03 s in the vector search, 3.3 s in the cross-encoder re-ranking and 5.2 s in the graph stage (which re-ranks the larger candidate pool a second time), against about 4.2 s generating the answer. Time to first token was 1.7 s with one user, 8.9 s with five and 24 s with ten. **So the default (graph-aware, 4-passage) preset is much slower under load than the dense presets measured in the Concurrency section above;** Re-ranking once instead of twice has since been done and measured with a controlled before/after (see Concurrency and load: p95 at 20 simultaneous requests 24.9 s to 17.2 s); a smaller candidate pool and running the re-ranker on the GPU are the next candidates.
