# Configuration

Where settings live and how to switch models or features. Back to the [README](../README.md).


Every model name, service address, path and tuning knob is defined once in `backend/settings.py`, with its default and the environment variable that overrides it (for example `GENERATOR_MODEL`, `EMBEDDING_MODEL`, `RERANKER_MODEL`, `QDRANT_URL`, `PIPELINE_PRESET`, `RETRIEVAL_WORKERS`, `RERANK_ONCE`, `HISTORY_*`, `CHAT_STRATEGY`, `AGENT_*`, `OCR_*`). The API, the Celery worker and the evaluation harness all read it, and each evaluation run saves the settings it ran with in `meta.json`, so a result can be traced back to its configuration. Secrets (database password, token-signing secret, data-encryption key) are kept out of that object on purpose and are read only where they are used, so dumping the configuration can never leak them. A test fails the build if a model name is hard-coded anywhere else. Note that changing `EMBEDDING_MODEL` requires re-indexing the documents.

## The model stack and its switches

The default stack (since 2026-11-19) is Qwen3.5-4B (4-bit), CUDA graphs, at most 12 answers in progress, the `enterprise_q35c` prompt and the re-ranker on the GPU. Each piece is a switch in `docker-compose.yml`, documented next to it and in `.env.example`; unset means the default.

| Setting | Default | What it does |
| :--- | :--- | :--- |
| `GENERATOR_MODEL` / `VLLM_MODEL` | `RedHatAI/Qwen3.5-4B-quantized.w4a16` | The answering model (`VLLM_MODEL` changes only the server, e.g. for the judge) |
| `VLLM_QUANTIZATION` | `compressed-tensors` | Must match the model's 4-bit format (`awq` for Qwen2.5) |
| `VLLM_MAX_NUM_SEQS` | `12` | Cap on answers in progress; queueing instead of preempting |
| `VLLM_ENFORCE_EAGER` | unset | `1` turns CUDA graphs off |
| `GENERATOR_THINKING` | `off` | `on` lets answers reason step by step (slower); `none` for models without the option |
| `PROMPT_PROFILE` | `enterprise_q35c` | System prompt; `enterprise` for Qwen2.5 |
| `RERANKER_DEVICE` | `cuda` (API), `cpu` (worker) | Where the cross-encoder runs |
| `HF_HUB_OFFLINE` | `1` | vLLM uses only the downloaded model; `0` once on a new machine |
| `KG_EXTRACTOR` | `ollama` | Graph extraction model: `ollama` (CPU) or `vllm` (GPU) |
| `KG_EXTRACT_MAX_TOKENS` | `2048` | Reply budget of the vLLM graph extractor |
| `ANSWER_CACHE_URL` | `redis://redis:6379/1` | Where saved answers to repeated questions are kept (local Redis, encrypted); empty = off |
| `ANSWER_CACHE_HOURS` | `24` | How long a saved answer is kept |

**Going back to the previous stack** (Qwen2.5-7B, eager mode, production prompt, CPU re-ranker): put these in `.env`, then `docker compose up -d`:

```bash
GENERATOR_MODEL=Qwen/Qwen2.5-7B-Instruct-AWQ
VLLM_QUANTIZATION=awq
VLLM_TOOL_PARSER=hermes
VLLM_REASONING_FLAG=              # empty: no reasoning parser
VLLM_LANGUAGE_MODEL_ONLY_FLAG=    # empty: load the whole model
VLLM_ENFORCE_EAGER=1
VLLM_MAX_NUM_SEQS=256
GENERATOR_THINKING=none
PROMPT_PROFILE=enterprise
RERANKER_DEVICE=cpu
```

**The evaluation judge** (Llama-3.1-8B, only one model fits an 8 GB GPU at a time): `VLLM_MODEL=hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4`, `VLLM_MAX_LEN=5120`, `VLLM_QUANTIZATION=awq`, `VLLM_TOOL_PARSER=llama3_json`, and the two `*_FLAG` variables empty.
