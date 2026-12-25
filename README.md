# MindSearch: Secure GraphRAG with Local LLMs

[![CI](https://github.com/nitin-dutt/MindSearch/actions/workflows/ci.yml/badge.svg)](https://github.com/nitin-dutt/MindSearch/actions/workflows/ci.yml)
[![License: All rights reserved](https://img.shields.io/badge/License-All%20rights%20reserved-lightgrey.svg)](LICENSE)
[![Python: 3.10+](https://img.shields.io/badge/Python-3.10%2B-brightgreen.svg)](https://www.python.org/)
[![LLM: Qwen3.5-4B on vLLM](https://img.shields.io/badge/LLM-Qwen3.5--4B%20on%20vLLM-purple.svg)](https://github.com/vllm-project/vllm)
[![Vector DB: Qdrant](https://img.shields.io/badge/Vector%20DB-Qdrant-red.svg)](https://qdrant.tech/)
[![Graph DB: Neo4j](https://img.shields.io/badge/Graph%20DB-Neo4j-blue.svg)](https://neo4j.com/)

**▶ Demo video:** [narrated walkthrough](https://nitinduttmajji-portfolio.netlify.app/projects/mindsearch/) (upload, access levels, a cited multi-hop answer, a blocked leak attempt). Original files: [Google Drive](https://drive.google.com/drive/folders/1y9MJixiNzN1oh6Vmlhvs36oWQpVo6SEL).

## What it is

A self-hosted question-answering system for private company documents. Every model runs on your own GPU, so documents and questions are never sent to a cloud AI service. It combines hybrid search, a knowledge graph for questions that need two documents, and a re-ranker. An optional deep mode runs a second search for harder questions, and repeated questions are answered from a local encrypted cache. Access rules are enforced inside the database queries, and stored text is encrypted.

## Results

**98.7% evidence recall on multi-hop questions, up from 79.3%.** Evidence recall is the share of questions where every passage needed for the answer reaches the model. Same 300 HotpotQA questions at each stage; the graded answers were written by Qwen3.5-4B:

| Stage | What it adds | Evidence recall | Correct answers |
| :--- | :--- | :---: | :---: |
| Baseline | Hybrid search + re-ranker, no graph | 79.3% | not graded |
| Fast mode (default) | + knowledge graph | 87.7% | 81.0% |
| **Deep mode** (optional) | + one follow-up search, 8 to 10 passages instead of 4 | **98.7%** | **86.3%** |

- **Gains (95% CI):** the graph adds 8.3 points of recall (+5.3 to +11.7) and deep mode 11.0 more (+7.7 to +14.7). Deep mode's answers are 5.3 points better than fast mode's (+1.3 to +9.7).
- **The cost:** with one user, deep mode's first word takes about 7 s, against about 0.5 to 1.8 s in fast mode.
- **How it was measured:** 200 of the 300 questions were used to design deep mode, and unclear answers were graded by hand, not blind. [Full comparison](docs/EVALUATION.md#normal-chat-and-deep-mode-side-by-side).

### Fast mode, before and now

![MindSearch results: multi-hop retrieval 0.79 to 0.88; multi-hop answers 0.66 to 0.74; single-hop answers 0.80 to 0.92; cited passages holding the answer 77% to 92%; "I don't know" on unanswerable questions 89.8% to 86.7% (within noise); valid questions wrongly refused 3.9% to 1.0%. At 20 concurrent requests: first word p50 11.7 s to 6.9 s, p95 15.8 s to 9.4 s, full answer p95 28.0 s to 13.4 s, throughput 1.1 to 2.0 requests/s; one user gets a full answer in 0.9 s.](docs/images/results.png)

- **Measured, not claimed:** the image uses frozen held-out question sets, paired 95% confidence intervals, alternating (A-B-A-B) load tests. Every number in the image traces to a result file ([`docs/figures/results.json`](docs/figures/results.json)).
- **Before / Now:** Qwen2.5-7B with a CPU re-ranker, against Qwen3.5-4B (4-bit) with a GPU re-ranker. The retrieval row compares hybrid search with graph-guided hops on 100 held-out questions; the table above repeats that comparison on 300. Its multi-hop answer score (0.74) is an automatic text match on those 100, so it is not comparable with the hand-graded 81.0%.
- **Details:** [Evaluation and results](docs/EVALUATION.md) · [Performance](docs/PERFORMANCE.md).

## How it works

1. **Upload:** documents are split into passages (scanned pages read with local OCR), embedded, encrypted and indexed; a language model extracts entities into a Neo4j graph.
2. **Search:** dense + keyword search (fused with Reciprocal Rank Fusion), filtered by the user's access level.
3. **Rank:** a cross-encoder re-scores the candidates; graph links pull in the second passage a multi-hop question needs.
4. **Answer:** the local model answers from numbered passages, cites them, or says "I don't know".
5. **Stream:** the answer arrives word by word, with its sources.

**Deep mode** (a switch in the chat, off by default) changes steps 3 and 4: it reads 8 passages, works out which fact is still missing, searches once more for it, and takes notes on the evidence before answering. That is three calls to the same local model.

**Repeated questions** skip steps 2 to 4: if someone with the same access already asked the same first question that day, and the documents they can see have not changed, the saved answer is shown and labelled as saved.

Diagram, components and code layout: [Architecture](docs/ARCHITECTURE.md).

## Features

- **Multi-hop retrieval:** entity graph + learned ranker; both needed passages found for 87.7% of questions, against 79.3% for hybrid search alone.
- **Deep mode:** one planned follow-up search for harder questions; evidence recall 98.7%, correct answers 86.3%.
- **Answer cache:** repeated questions answered in 0.01 to 0.04 s instead of 0.5 to 2.3 s. Kept in local Redis, encrypted, and never shared between people with different access. If Redis stops, questions are still answered.
- **Trustworthy answers:** numbered citations and a calibrated "I don't know".
- **Access control:** clearance levels + departments, one policy compiled into vector, keyword and graph queries.
- **Encryption at rest:** AES-GCM-256, each ciphertext bound to its record.
- **Scanned documents:** local OCR; the answer is in the indexed text for 79.6% of questions (0% without OCR).
- **Follow-up questions:** rewriting gets the right fact into 87% of answers, against 68% without it.
- **Observability:** per-stage timings, outcomes and a Grafana dashboard.
- **Engineering:** 690 backend tests passing, CI, pinned versions, health checks, every option behind a switch.

## Quickstart

Needs Docker, an NVIDIA GPU (developed on an 8 GB RTX 5070 Laptop) and the NVIDIA Container Toolkit.

```bash
git clone https://github.com/nitin-dutt/MindSearch.git
cd MindSearch
cp .env.example .env
python -c "import secrets; print(secrets.token_urlsafe(48))"   # put it in .env as MINDSEARCH_JWT_SECRET
python backend/encryptor.py new-key                             # put it in .env as MINDSEARCH_DATA_KEY (back it up)
python backend/manage_users.py add alice --level Manager --roles Admin
HF_HUB_OFFLINE=0 docker compose up --build    # first start only: downloads the model (about 5.5 GB)
```

Also set `NEO4J_PASSWORD` in `.env`. Uploads build a knowledge graph: set `KG_EXTRACTOR=vllm` in `.env` to use the GPU model that is already running, or run Ollama for the default CPU extractor; otherwise uploads fail with that reason.

Then open the UI at `http://localhost:8080` (API: `http://localhost:8000`, Grafana: `http://localhost:3000`). Later starts: `docker compose up -d`. Full setup, local development and tests: [Development](docs/DEVELOPMENT.md).

## Configuration

Every setting has one default in `backend/settings.py` or `docker-compose.yml` and can be overridden from `.env`. Every piece of the default stack is a switch, so the previous stack (Qwen2.5-7B, CPU re-ranker) is a few settings away. Deep mode is chosen per question in the chat; the answer cache is on by default (`ANSWER_CACHE_URL=` turns it off, `ANSWER_CACHE_HOURS` sets how long answers are kept). See [Configuration](docs/CONFIGURATION.md).

## Honest limits

- Benchmarks are public datasets (SQuAD, HotpotQA, DocVQA), not real company documents.
- 98.7% is evidence recall, not accuracy: deep mode still gets about 1 in 7 multi-hop questions wrong.
- Deep mode's gain comes from the follow-up search and the extra passages, not the graph: without the graph it reaches 98.3% recall.
- Deep mode is for occasional hard questions: with 20 people using it at once, the first word takes 75 s (median) on this GPU.
- The answer cache matches the same wording only (capitals and spacing are ignored); a reworded or follow-up question runs the full search.
- About 1 in 12 cited passages does not hold the answer, so citations reduce but do not remove made-up answers.
- "20 concurrent requests" means 20 requests in flight at once on one laptop GPU; real users load the server far less.
- Entity names and embeddings are not encrypted, and there is no built-in TLS. See [Security](docs/SECURITY.md).
- A full outbound-traffic test of the self-hosted claim is still open.

## Documentation

| Page | What is in it |
| :--- | :--- |
| [Architecture](docs/ARCHITECTURE.md) | Goals, diagram, request path, project structure, key outcomes |
| [Evaluation and results](docs/EVALUATION.md) | Method, every result table, confidence intervals, result files |
| [Performance](docs/PERFORMANCE.md) | Load tests and the observability dashboard |
| [Security](docs/SECURITY.md) | What is protected, the known limits, encryption cost |
| [Configuration](docs/CONFIGURATION.md) | Settings, model stack, answer cache, switches |
| [Development](docs/DEVELOPMENT.md) | Full setup, local development, tests and CI |
| [API](docs/API.md) | Login, upload, streamed chat, documents |
| [Roadmap](docs/ROADMAP.md) | What is next |

## License

All rights reserved: published for viewing and assessment only. See [LICENSE](LICENSE). Third-party packages, models and datasets keep their own licenses.

**Author:** Nitin Dutt · [@nitin-dutt](https://github.com/nitin-dutt)
