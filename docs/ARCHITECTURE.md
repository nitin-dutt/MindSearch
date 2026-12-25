# Architecture

How MindSearch is built: goals, components, the request path and the code layout. Back to the [README](../README.md).

## Core Objectives

1. **Eliminate Vector Search Blind Spots (Multi-Hop GraphRAG):** Standard vector search struggles when information is scattered across non-contiguous paragraphs. MindSearch links every entity to the passages that mention it in Neo4j, follows those links from the entities in the question and in the best passages, and ranks the candidates with a small trained ranker (see Multi-hop retrieval below for the measured result and its limits).
2. **Document-Level Security (encryption at rest + policy-driven access control):** Unauthorized text never reaches the LLM prompt, because it is filtered out at the database query level before the prompt is built. Chunk text is AES-GCM-256 encrypted and each ciphertext is bound to its record and access rule; identity comes from signed login tokens.
3. **High-Throughput Local Inference:** Maximize local GPU hardware utilization via **vLLM** (PagedAttention, continuous batching, CUDA graphs and 4-bit quantization; Qwen3.5-4B by default since 2026-11-19, Qwen2.5-7B AWQ before) Knowledge-graph extraction runs either on the same vLLM model (`KG_EXTRACTOR=vllm`, fast, GPU) or on a larger CPU model through Ollama (`KG_EXTRACTOR=ollama`, the default, slower).
4. **Asynchronous Non-Blocking Scalability:** Decouple document parsing, embedding, and graph generation into background task queues using **Celery & Redis**.
5. **Continuous Empirical Validation:** Rigorously validate context precision, recall, and faithfulness using an automated, separate-pass **RAGAS LLM-as-a-Judge** pipeline, checked against human labels.

## System Architecture

```
                                  ┌──────────────────────────────┐
                                  │     React Web UI / API       │
                                  └──────────────┬───────────────┘
                                                 │
                                                 ▼
                                     FastAPI Gateway (Port 8000)
                                      ├── Prometheus Instrumentator
                                      └── JWT Login + Access Policy
                                     /                            \
           [Ingest: Async / Non-Blocking]                    [Chat: Low-Latency Query]
                         │                                                │
                         ▼                                                ▼
             Celery Worker + Redis Queue                       RAG Pipeline Orchestrator
             ├── Chunker + OCR (Tesseract)                                ├── Follow-up Rewrite + Entities
             ├── AES-GCM 256-bit Encryptor                                ├── Qdrant Vector Retrieval (RBAC Filter)
             ├── Embedder (all-MiniLM-L6-v2)                              ├── On-The-Fly Decryptor
             └── Graph Builder (LLM + spaCy)                              ├── Neo4j Subgraph Extraction (1-2 Hop)
                         │                                                ├── MS-MARCO Cross-Encoder Re-Ranking
                         ▼                                                │   (Hybrid Pool Scored Once + Graph Hops)
               ┌───────────────────┐                                      └── Refusal Gate + Numbered Passages
               │  Storage Layer    │                                                 │
               ├───────────────────┤                                                 ▼
               │ Qdrant Vector DB  │ ◄──────────────────────────────────── Local vLLM Inference Engine
               │ (Encrypted Docs)  │                                       (Qwen3.5-4B, 4-bit w4a16)
               ├───────────────────┤                                                 │
               │ Neo4j Graph DB    │ ◄──────────────────────────────────── Streaming Response (SSE)
               │ (Entities/Rel.)   │
               └───────────────────┘
```

## How It Works (End-to-End Pipeline)

### 1. Asynchronous Ingestion & Graph ETL
1. **Chunking (`chunker.py`):** Ingested documents (PDF, DOCX, TXT, Markdown, and PNG/JPEG pictures) are split into passages of about 150 words with 20 words of overlap. Hard-wrapped PDF lines are re-flowed into sentences (and line-end hyphenation is repaired), paragraphs longer than a passage are cut at sentence boundaries, and every PDF passage keeps its page range so sources can say "page 3". Before this, 6-8% of passages exceeded the embedding model's 256-token limit (their tails were never searchable); now 0.2% do. The benchmark corpora (one whole passage per line) are chunked exactly as before (all 12,081 chunks identical), so earlier results are unaffected. Scanned pages are read with OCR (next paragraph).
   **Scanned pages and pictures (`ocr.py`):** a PDF page that holds a picture but almost no text, a picture embedded in a Word file, and an uploaded image are read with **Tesseract OCR running locally in the worker container** (no cloud OCR, so documents never leave the machine). The text goes through the same chunking, encryption, access rule, graph building and delete path as typed text, and is cited as "page 3 (scanned)". A page read with low confidence is **reported** on the document ("could not read page 7") instead of being indexed as noise, and a file with no readable text is marked failed with the reason. Images are untrusted input, so pages per document, pixels per image and seconds per page are capped (`OCR_MAX_PAGES`, `OCR_MAX_PIXELS`, `OCR_PAGE_TIMEOUT_S`). Supported: printed text in scans and images. **Not** supported: handwriting, charts read as data, tables rebuilt as tables. **Measured** on 20 real scanned pages from DocVQA with 54 human-written questions (Tesseract 5.5.0, AMD Ryzen 9 8940HX CPU, no GPU): the answer appears in the indexed text for 0% of questions before OCR and **79.6%** after (page uploaded as a JPEG; 75.9% inside an image-only PDF), at about **1 second per page**. Misses are mostly numbers in charts, table cells and forms with dotted lines. The letter soup that dotted form lines turn into ('....sscceee') is removed by its shape; engine confidence was tested for this on separate pages and rejected, because it also removed real text. This measures the OCR text, not the chat's final answer (`python -m evaluation.ocr_eval`).
2. **At-Rest Encryption (`encryptor.py`):** Each plaintext chunk is encrypted with **AES-GCM 256-bit** authenticated encryption before disk persistence.
3. **Dense and keyword indexing (`chunk_store.py`, `embedder.py`, `sparse.py`):** Chunks become 384-dimensional dense vectors (`all-MiniLM-L6-v2`) and BM25-style keyword vectors. Both, the encrypted ciphertext and the document's access rule (level, groups, users) are stored in **Qdrant**.
4. **Knowledge Graph Extraction (`kg_builder.py`):** Subject-relation-object facts are extracted by an LLM (Ollama or the vLLM model), named entities are also found directly in the text with spaCy, and everything is written to **Neo4j**: `Entity` nodes, relationship edges, and `MENTIONED_IN` links from each entity to the passages that mention it (plus passage titles as the "page" of an entity). Every edge carries the document's access rule.
5. **Background Task Execution (`ingestion.py`, `worker.py`):** FastAPI dispatches ingestion tasks directly to **Celery** via **Redis**, guaranteeing zero API request blocking or upload timeouts.

### 2. Hybrid GraphRAG Retrieval
When a user submits a query:
- **Hybrid Retrieval:** The query is matched two ways inside Qdrant: by meaning (dense embedding) and by exact words (a BM25-style keyword vector), and the two rankings are fused with Reciprocal Rank Fusion. Keywords catch names, identifiers and numbers that embeddings blur. A filter generated from the organization's access policy (user's level and groups vs. the document's minimum level and groups) is applied inside the Qdrant query, so unauthorized chunks are never returned. The same rule filters every hop of the Neo4j graph traversal.
- **On-the-Fly Decryption:** Retrieved ciphertext chunks are decrypted in-memory into plaintext.
- **Graph-guided passage hops:** The graph links every entity to the passages that mention it. Entities named in the question and entities found in the best passages (the bridge) lead to other passages, and a hop-aware ranker picks the final four. The same access rule filters every graph step and the passage fetch from Qdrant.

**Scored once.** With graph hops on, the cross-encoder used to score the search pool twice per question (once to pick the top passages, again inside the hop step). The search step now returns the score of every pool passage and the hop step reuses them, so about 20 of the roughly 55 passage scorings per question are gone, with identical scores (a test checks that the passages chosen are the same). Measured on the default preset: p95 time to first token at 20 simultaneous requests went from 24.9 s to 17.2 s with the same retrieval quality (see [Concurrency and load](PERFORMANCE.md#concurrency-and-load)).

### 3. Cross-Encoder Noise Filtering
Raw graph queries often retrieve true-but-tangential facts that degrade answer precision. MindSearch passes both the decrypted document chunks and the graph triples through a **Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`)**:
- Assigns direct semantic relevance scores to `[query, chunk]` and `[query, graph_fact]` pairs.
- In the default preset the hop-aware ranker sends 4 passages and no graph facts (adding facts to the prompt was measured and gave no gain). The single-hop presets send up to 3 passages (fewer when the lower ones score far below the best, see the dynamic context cutoff below); `full_hybrid` also adds the 3 highest-scoring graph facts.

### 4. Guardrailed Generation
The filtered context is structured using explicit XML boundary tags (the `<kg_fact>` lines appear only in the `full_hybrid` preset):
```xml
Context:
<doc id="1">Document passage 1...</doc>
<doc id="2">Document passage 2...</doc>
<kg_fact>EntityA -> RELATION -> EntityB</kg_fact>

Question:
What are the requirements for deployment?
```
- **Inference Server:** Prompt is dispatched to **vLLM** serving `RedHatAI/Qwen3.5-4B-quantized.w4a16` (Qwen3.5-4B, 4-bit; default since 2026-11-19, Qwen2.5-7B-Instruct-AWQ before) at `temperature=0.1`, with its step-by-step 'thinking' switched off, CUDA graphs and at most 12 answers in progress. See [Generator upgrade](EVALUATION.md#generator-upgrade-qwen35-4b-2026-11-19).
- **System Instructions:** The production prompt confines the model to the numbered passages, asks it to cite them as `[1]`, `[2]`, to combine several documents when a question needs it, and to answer with one fixed "I don't know" sentence when the documents do not contain the answer (see [Citations and "I don't know"](EVALUATION.md#citations-and-i-dont-know)). The original 1-2 sentence prompt is kept as the `benchmark` profile so earlier results stay reproducible. With Qwen3.5 the default profile is `enterprise_q35c`: the same rules plus an 'exactly the same person, thing, place or time' check and one worked example of the refusal, tuned on dev sets only.
- **Streaming:** Tokens stream back in real-time via Server-Sent Events (SSE).

## Project Structure

```
MindSearch/
├── docker-compose.yml              # Stack: API, vLLM, Neo4j, Redis, Qdrant, Celery worker, UI, Prometheus, Grafana (pinned, health-checked)
├── docker-compose.eval.yml         # Overlay: run against the current source without rebuilding
├── .env.example                    # Secrets template (copy to .env, which is git-ignored)
├── .github/                        # CI workflow (lint, tests, Docker build, audit)
├── ruff.toml, LICENSE, README.md
├── prometheus/prometheus.yml       # Prometheus scrape configuration
├── samples/                        # Example documents
├── demo_data/                      # The demo files: one per access level, plus a scanned memo (read with OCR)
├── docs/                           # Threat model; archive/ holds the pre-harness evaluation run cited above
│
├── backend/
│   ├── main.py, api.py             # uvicorn entry point; HTTP API: login, chat (SSE), ingest, documents, per-request authorization
│   ├── settings.py                 # Central configuration: every model name, address and knob (53 settings, no secrets)
│   ├── auth.py, access_policy.py   # Signed tokens + scrypt; the one access rule compiled into Qdrant and Neo4j filters
│   ├── org_policy.yaml, org_policies/   # Active policy and example policies (flat, hierarchy, departmental, matrix)
│   ├── manage_users.py, uploads.py, ratelimit.py, audit.py   # Users CLI; safe uploads; login rate limiter; audit log
│   ├── rag_pipeline.py, pipeline_config.py   # Config-driven pipeline and its presets (dense_only ... hybrid_graph_chunks)
│   ├── chat.py                     # One chat turn: plan or rewrite, search, refuse or answer, as typed events (the API only streams them)
│   ├── chunker.py, embedder.py, sparse.py    # Chunking; the embedding model; BM25-style keyword vectors with keyed ids
│   ├── chunk_store.py, vector_db.py   # The one place passages are stored and read: access filter, encryption, integrity check
│   ├── retriever.py, reranker.py   # Search + cross-encoder re-ranking with a dynamic cutoff
│   ├── graph_ranker.py             # Hop-aware ranker (learned weights) for multi-hop questions
│   ├── kg_builder.py, kg_extractors.py   # Entity graph (entity-to-passage links), extraction with cache
│   ├── conversation.py             # Follow-up rewriting and server-side history limits
│   ├── agent.py                    # Optional search-as-a-tool strategy (CHAT_STRATEGY=agent), off by default
│   ├── adapters/                   # Optional add-ons around the pipeline (answer cache; deep mode, off by default; its evaluation; API client)
│   ├── ocr.py                      # Local Tesseract OCR for scanned pages and pictures, with size and time limits
│   ├── answers.py, budget.py       # 'I don't know' detection and citations; fitting the prompt into the model window
│   ├── doc_identity.py, doc_registry.py  # Deterministic ids (idempotent ingestion); document registry
│   ├── encryptor.py                # AES-GCM-256, key from environment, ciphertext bound to record + access rule
│   ├── ingestion.py, worker.py     # A document's life (queued, processing, done or failed); the Celery task that runs it
│   ├── llm.py                      # vLLM client: prompts, streaming, tool calls
│   ├── prepare_large_dataset.py, prepare_hotpot_dataset.py, prepare_unanswerable.py   # Build the SQuAD, HotpotQA and 'I don't know' sets
│   ├── evaluation/                 # generate, judge, report, metrics, retrieval_bench, hop_tune, graph_diagnose, calibration,
│   │                               #   ocr_eval (scanned pages), conversation_eval + prepare_conversations (multi-turn), results/
│   ├── loadtest/                   # Concurrency load test and its results
│   ├── tests/                      # 644 automated tests (access control, auth, API, encryption, graph, OCR, chat, failure paths, switches)
│   ├── requirements*.txt, constraints.txt, .coveragerc, Dockerfile   # Pinned dependencies, full lock, coverage config
│
└── web/
    ├── src/                        # React + TypeScript UI: login, upload with access level/groups, documents, chat with sources
    ├── Dockerfile, nginx.conf      # nginx serves the built app and forwards /api to the API
    └── package.json
```

## Key Outcomes

> **Status:** security claims are verified by automated tests, including attack tests; limits are listed under [Security Model and Limits](SECURITY.md#security-model-and-limits). The multi-hop claim is now measured on a held-out set (see [Multi-hop retrieval](EVALUATION.md#multi-hop-retrieval-the-graphs-job), with its limits). Observability is implemented and was verified live with real traffic (see [Observability](PERFORMANCE.md#observability)). Distributed tracing is not built.

- 🛡️ **Policy-driven access control, verified:** one access rule (clearance levels + departments + super roles, defined per organization in `org_policy.yaml`) is compiled into both the Qdrant filter and the Neo4j filter. An exhaustive test checks every user against every document ACL for five organization structures and confirms both databases return exactly what the rule allows. Chunk text is AES-GCM-256 encrypted with a key kept outside the data, and ciphertext is bound to its record and ACL so database tampering cannot widen access. Limits (for example plaintext graph entity names, no built-in TLS) are listed under [Security Model and Limits](SECURITY.md#security-model-and-limits).
- ⚡ **Data stays on-prem:** a self-hosted pipeline running on a local NVIDIA GPU. Documents and questions are processed on your own machines and never sent to a cloud AI service.
- 🧠 **Multi-hop retrieval via a knowledge graph:** both supporting passages reach the model for 88% of 100 held-out HotpotQA questions (re-run 2026-11-17; 87% when first measured) versus 79% for a hybrid baseline with the same four passages (+9 points, 95% CI +4 to +15) and 73% for the original dense pipeline. Answer accuracy rose less with the previous generator (0.63 to 0.68 when first measured; its ceiling with perfect passages was 0.81); with the current Qwen3.5-4B it is 0.74 on the same questions.
- 🔁 **A newer, smaller model that answers better:** chosen by what fits an 8 GB GPU (real 4-bit file sizes and KV memory per token), Qwen3.5-4B replaced Qwen2.5-7B: held-out multi-hop answers 0.66 to 0.74 (+8 points, 95% CI +2 to +15), single-hop 0.80 to 0.92, cited passages that hold the answer 77% to 92%, valid questions wrongly refused 3.9% to 1.0%; it says "I don't know" to 86.7% of unanswerable questions (89.8% before, within the confidence interval). See [Generator upgrade](EVALUATION.md#generator-upgrade-qwen35-4b-2026-11-19).
- 🚀 **Faster under load on one 8 GB GPU:** with the re-ranker on the GPU, CUDA graphs and a cap on answers in progress, at 20 concurrent requests the first word arrives in 6.5-7.2 s instead of 11.5-12.0 s (p50), the slowest full answers (p95) in about 13.5 s instead of 26-30 s, and throughput doubles (1.1 to 2.0 requests/s); one user gets a full answer in about 0.9 s.
- 📄 **Scanned documents:** pages that are only pictures of text are read with local OCR; on 20 real scanned pages the answer appears in the indexed text for 79.6% of 54 questions (0% without OCR), at about 1 second per page, and answers cite them as 'page N (scanned)'.
- 💬 **Follow-up questions:** on 100 hand-written multi-turn chats, rewriting follow-ups gets the right fact into 87% of answers, the same as typing the full question, against 68% without rewriting.
- 📈 **Observability:** per-stage timings of every chat request (question embedding, vector search, decryption, re-ranking, graph hop, model), how each request ended (answered, refused, failed ...), ingestion counters, and an auto-provisioned Grafana dashboard; see [Observability](PERFORMANCE.md#observability).
