# Setup, development and tests

Full setup notes, local development without Docker, and the test suite. Back to the [README](../README.md).

## Quickstart & Setup

### Prerequisites
- Docker & Docker Compose
- NVIDIA GPU with CUDA drivers installed. Developed and measured on an 8 GB RTX 5070 Laptop GPU (one quantized model at a time: Qwen3.5-4B by default; the cross-encoder re-ranker shares the GPU)
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) configured

### 1. Clone the Repository
```bash
git clone https://github.com/nitin-dutt/MindSearch.git
cd MindSearch
```

### 2. Configure secrets and create a user
```bash
cp .env.example .env            # then fill it in; compose refuses to start without it
python -c "import secrets; print(secrets.token_urlsafe(48))"    # -> MINDSEARCH_JWT_SECRET
python backend/encryptor.py new-key                              # -> MINDSEARCH_DATA_KEY (back this up!)
python backend/manage_users.py add alice --level Manager --roles Admin   # prompts for a password
```
Levels, departments and super roles come from `backend/org_policy.yaml`. Ready-made policies for other organization shapes (flat startup, bank-style hierarchy, departmental enterprise, matrix org) are in `backend/org_policies/`.

### 3. Launch with Docker Compose
```bash
docker compose up --build
```
**First start on a new machine:** vLLM does not contact the internet by default (`HF_HUB_OFFLINE=1`: it uses only the model already downloaded). For the very first start, which downloads the model (about 5.5 GB), run `HF_HUB_OFFLINE=0 docker compose up --build` once. The API image carries a CUDA PyTorch for the GPU re-ranker (about 12 GB); `TORCH_CUDA=0` with `RERANKER_DEVICE=cpu` builds the 3 GB CPU-only image instead. To run the previous stack (Qwen2.5-7B, CPU re-ranker): `docker compose --env-file .env --env-file models/qwen25-7b.env up -d`.
Every image and Python package version is pinned (`docker-compose.yml`, `backend/requirements*.txt`, `backend/constraints.txt`), so a build today matches the one that was measured. Each service has a health check and `depends_on` waits for it, so the API only starts once Redis, Neo4j, Qdrant and the model server are really ready (the first start downloads the model and takes several minutes). Memory limits are set per service. On Windows, Docker Desktop gets only half of the machine's RAM by default; the full stack (about 11 GB in use with the model loaded) is more comfortable with an explicit limit in `%UserProfile%\.wslconfig`, e.g. `[wsl2]` / `memory=24GB`, followed by `wsl --shutdown`.

**Graph extraction model.** Building the knowledge graph needs a language model. With the default `KG_EXTRACTOR=ollama` it uses `qwen2.5:14b-instruct` through an Ollama server on the host (`ollama pull qwen2.5:14b-instruct`; runs on the CPU, slow, about 11 GB of RAM). Set `KG_EXTRACTOR=vllm` in `.env` to use the vLLM model that is already running instead (GPU, fast). With the default generator that is Qwen3.5-4B (no thinking; the JSON format is enforced by the server). Measured on the HotpotQA dev set against the graph built by Qwen2.5-7B: both passages in context 0.765 = 0.765, answers 0.765 vs 0.775, 24,850 facts vs 14,060, and 0.3% of passages failed to extract (Qwen2.5: 1.2%). Getting there took a 2,048-token reply budget (`KG_EXTRACT_MAX_TOKENS`; at 800, 119 of 133 failures were cut-off replies) and a cap of 60 facts per passage in the server-enforced schema (the rest were repetition loops, one fact written 63 times). If the chosen extractor cannot be reached, uploads are marked failed with that reason rather than stored without a graph.

Sign in at the UI with the user you created. This starts (infrastructure ports listen on localhost only):
- **FastAPI Gateway:** `http://localhost:8000`
- **Web UI:** `http://localhost:8080`
- **Neo4j Browser:** `http://localhost:7474`
- **vLLM Engine:** `http://localhost:8001`
- **Prometheus:** `http://localhost:9090`
- **Grafana:** `http://localhost:3000`

### Tests and CI
Every push and pull request runs `.github/workflows/ci.yml`: lint (`ruff`), the full pytest suite against real Neo4j and Qdrant service containers with a coverage report, a Docker build of both images with an import smoke test, and a `pip-audit` of the pinned dependency lock (it fails on any new advisory; three advisories that have no fixed release yet are ignored by name in the workflow). The suite measures 88% line coverage of the application code (`backend/.coveragerc` excludes tests, evaluation scripts and one-off tools), and CI fails if it drops below 80%. The suite has 644 tests (all passing inside the worker container on 2026-11-19; 12 skipped there because they need the compose files or a GPU), and the API image is about 3.0 GB (it was 11.5 GB before CPU-only torch). To run the same checks locally:
```bash
ruff check .
cd backend && python -m pytest tests -q --cov=. --cov-config=.coveragerc --cov-report=term
```
(inside the Compose stack: `docker compose -f docker-compose.yml -f docker-compose.eval.yml exec -T celery_worker python -m pytest tests -q`).

### 4. Local Development (Without Docker)
```bash
# 1. Create and activate virtual environment
python -m venv venv
venv\Scripts\activate   # Windows
# source venv/bin/activate # Linux/macOS

# 2. Install dependencies
pip install -r backend/requirements.txt -c backend/constraints.txt   # add requirements-eval.txt for the evaluation harness

# 3. Ensure local Neo4j, Qdrant, Redis and vLLM are running (and Ollama if KG_EXTRACTOR=ollama)

# 4. Start Backend
cd backend
python -m uvicorn main:app --reload --port 8000

# 5. Start the web UI (http://localhost:5173; it forwards /api to the backend on port 8000)
cd ../web
npm install
npm run dev
```
