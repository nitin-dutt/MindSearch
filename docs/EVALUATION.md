# Evaluation and results

How quality is measured and every result table, with confidence intervals and the result files behind them. Back to the [README](../README.md).

## Empirical Metrics & Evaluation

Every number in this section is produced by a script in this repo and stored in a result file under
`backend/evaluation/results/` (or `docs/archive/` for the pre-harness run). Nothing is hand-entered.
Open issues and planned work are listed under [Future Roadmap](ROADMAP.md#future-roadmap--next-steps).

## How evaluation works

| Stage | Script | What it measures | Needs an LLM judge? |
| :--- | :--- | :--- | :---: |
| Pass 1 | `evaluation/generate.py` | Retrieval: Recall@k, Hit@k, MRR, nDCG@k, full-support@k (all hops found). Answers: contains-gold, token recall. Graph coverage, latency. | No |
| Pass 2 | `evaluation/judge.py` | RAGAS: context precision, context recall, faithfulness, answer relevancy | Yes (separate model) |
| Report | `evaluation/report.py` | Tables with 95% bootstrap CIs and paired differences between configs | No |

- **Judge-free retrieval metrics are exact**: each question stores its gold passage(s), and a retrieved chunk counts only if it contains that passage text.
- **Ablation configs** (`pipeline_config.py`): from `dense_only` and `dense_rerank` up to `hybrid_rerank` and the default `hybrid_graph_chunks` (hybrid search, re-ranker, graph-guided hops); the file lists every preset.
- **Clean index per run**: evaluation uses its own Qdrant index and encryption key (`qdrant_eval/`), rebuilt only when the corpus, chunking or embedder changes.
- **Two datasets**: SQuAD v1.1 (single-hop control) and HotpotQA distractor (multi-hop, where the graph is supposed to help).
- **Independent judge**: the 8 GB GPU cannot hold two models, so generation and judging are separate passes. `judge.py` stamps `self_judged: true` if the judge model equals the generator.

```bash
# from backend/
python prepare_large_dataset.py && python prepare_hotpot_dataset.py
python -m evaluation.generate --dataset squad  --config dense_only
python -m evaluation.generate --dataset squad  --config dense_rerank
KG_EXTRACTOR=vllm python -m evaluation.generate --dataset hotpot --config hybrid_graph_chunks --reset-graph   # WIPES the connected Neo4j
python prepare_hotpot_dataset.py --name hotpot_b --skip 200 --n 100        # the untouched held-out multi-hop set
python -m evaluation.retrieval_bench --dataset squad_dev_xl --models all-MiniLM-L6-v2   # embedder / hybrid comparison
python -m evaluation.ocr_eval fetch && python -m evaluation.ocr_eval run        # OCR on 20 real scanned pages
python -m evaluation.prepare_conversations && python -m evaluation.conversation_eval   # 100 hand-written multi-turn chats
python -m loadtest.chat_load --label <name> --levels 1,5,10,20   # latency under load (needs the running stack)
python -m evaluation.judge --run-dir evaluation/results/<run_id> --judge-model <model> --judge-url <vLLM URL>
python -m evaluation.report "evaluation/results/squad__*" --baseline dense_only
```

## Generator upgrade: Qwen3.5-4B (2026-11-19)

**Why a 4B model.** On the 8 GB GPU the limit is memory, not benchmark tables: vLLM gets 6.74 GiB and a model must fit its weights *plus* room for the KV cache (its notes on the text it is reading). Checked against the 2025-26 releases on Hugging Face (real 4-bit file sizes and architectures): Qwen3.5-9B and Gemma-4-12B need 7.6-10 GB as 4-bit files, Granite / Ministral / Olmo need 128-160 KB of KV per token (Qwen2.5-7B: 56 KB). Qwen3.5-4B is a *hybrid* model (24 of 32 layers keep a small fixed-size summary instead of notes on every word): 32 KB per token, KV cache 17,128 tokens with CUDA graphs (Qwen2.5-7B: 12,016). Everything below was measured on this machine, paired against the Qwen2.5-7B runs on the same questions; the prompt was tuned on dev sets only.

| Benchmark | Qwen2.5-7B | **Qwen3.5-4B (default)** | Paired difference (95% CI) |
| :--- | :---: | :---: | :---: |
| HotpotQA `hotpot_b`, answer contains gold | 0.66 | **0.74** | **+0.080 (+0.020 to +0.150)** |
| HotpotQA `hotpot_b`, cited passages that hold the answer | 0.77 | **0.92** | |
| 'I don't know' on unanswerable questions (`squad_unans_b`) | 89.8% | 86.7% | -0.031 (-0.071 to 0.000), within noise |
| Valid questions wrongly refused | 3.9% | **1.0%** | -0.029 |
| SQuAD answers contain gold (answerable) | 0.804 | **0.922** | **+0.118 (+0.049 to +0.186)** |
| Multi-turn chats (CONV-03), answer contains gold | 0.871 | 0.929 | +0.059 (-0.012 to +0.141) |

Speed, load test with the re-ranker on the GPU (default) vs the previous stack (Qwen2.5-7B, re-ranker on the CPU); two runs each, seconds:

| Simulated users | First word p50 | First word p95 | Full answer p95 | Requests/s |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 0.87-0.88 -> **0.59-0.60** | 1.06-1.46 -> **0.70-0.72** | 1.82-1.90 -> 1.75-2.00 | 0.66-0.71 -> **0.96-0.98** |
| 5 | 2.33-2.37 -> **1.45-1.65** | 3.48-4.21 -> **2.12-2.27** | 7.59-7.76 -> **3.58-4.10** | 0.97-1.00 -> **1.85-1.94** |
| 10 | 3.48-3.73 -> **2.28-2.81** | 5.75-7.74 -> **4.14-4.70** | 14.20-14.96 -> **7.90-8.25** | 1.13-1.21 -> **2.05-2.28** |
| 20 | 11.50-11.95 -> **6.52-7.20** | 15.47-16.07 -> **9.28-9.44** | 26.23-29.84 -> **13.09-13.80** | 1.12-1.14 -> **1.94-2.02** |

What it took, each step measured and each failure loud at start-up: `--language-model-only` (Qwen3.5 can read images; without it vLLM reserved memory for a worst-case image and had no KV room); thinking off (`GENERATOR_THINKING`); CUDA graphs instead of eager mode (1-user full answer 1.76 -> 1.2 s), which on a hybrid model needs a cap on answers in progress (`VLLM_MAX_NUM_SEQS=12`); the re-ranker on the GPU, because faster answers moved the queue to the CPU search step; `HF_HUB_OFFLINE=1` (vLLM's first chat request looked up the model online and, with the connection failing, took 33 s) and a health check that generates one token. Rejected along the way: FP8 KV cache (garbled answers), ONNX int8 re-ranker (gain within noise), multi-token prediction together with CUDA graphs (does not fit in 8 GB), 8 passages instead of 4 for Qwen2.5 (no held-out gain, fewer refusals). The previous stack is one command away: `docker compose --env-file .env --env-file models/qwen25-7b.env ... up -d`.

Honest limits: the 'I don't know' rate is 3 points lower than before (within the confidence interval, but the point estimate is lower); `hotpot_b` and `squad_unans_b` were used twice for Qwen3.5 (first with the production prompt, then with the dev-tuned one); load-test '20 users' are 20 requests in flight at once. The result tables below this section were measured with Qwen2.5-7B unless they say otherwise.

## Re-run after the code restructure (2026-11-17)

Every published number below was re-run on the same frozen sets with the same settings after the chat, storage and ingestion code was restructured, to check nothing regressed (runs tagged `rerun_20261117` in `backend/evaluation/results/`):

| Benchmark | Published | Re-run |
| :--- | :---: | :---: |
| HotpotQA `hotpot_b`, both supporting passages in context: graph (default) / hybrid baseline | 0.87 / 0.79 | **0.88 / 0.79** |
| SQuAD test, recall@3 / MRR: dense, + re-ranker, + dynamic context | 0.970/0.900, 1.000/0.967, 0.990/0.962 | identical |
| 'I don't know' (`squad_unans_b`): refuses unanswerable / wrongly refuses valid | 89.8% / 4.9% | **89.8% / 3.9%** |

Answers moved by at most 2 points, within their confidence intervals. On HotpotQA the graph's answer gain is +0.04 (CI -0.01 to +0.10) with today's 'I don't know' prompt and gate, so it is reported as positive but not conclusive; the retrieval gain (+0.09, CI +0.04 to +0.15) is clear.

**Why two datasets.** SQuAD is single-hop (the answer is in one passage), so it is the control: a graph cannot help there, and it shows the graph does no harm while measuring search, re-ranking and refusal. HotpotQA is multi-hop (two linked passages), where the graph should help, so it carries the headline result.

## Multi-hop retrieval (the graph's job)

A single-hop question (SQuAD) needs one passage, so a graph cannot help; a multi-hop question needs two linked passages, and the second does not look like the question ("What is the school where the Wilmslow Show is held designated as?": the answer sits in the school's own page). Evaluated on HotpotQA (distractor setting, 2 supporting passages per question), with a pipeline that fails here when both are not in the context.

**What the graph does.** At ingestion, every passage is linked to the entities it mentions (entities from LLM-extracted facts, named entities found directly in the text, and the passage's own leading title as the "page" of that entity). At query time the entities named in the question and those of the top passages (the bridge) lead to other passages; the cross-encoder score is combined with graph signals (how many question entities a passage covers; whether it is the page of a question entity or of a bridge entity) by a small logistic-regression ranker (`graph_ranker.py`, 5 weights, plain arithmetic at query time). Four passages are sent to the model instead of three.

**Result on 100 held-out questions** (`hotpot_b`: never used to build, tune or choose anything; judge-free, paired bootstrap 95% CIs, `evaluation/results/hotpot_b__*`; first measured 2026-10-11, re-run 2026-11-17 with 0.88 vs 0.79, see above):

| Pipeline | Both supporting passages in context | Answer contains gold |
| :--- | :---: | :---: |
| Dense + rerank, 3 passages (previous pipeline) | 0.730 | 0.630 |
| Hybrid + rerank, 3 passages | 0.750 | 0.640 |
| Hybrid + rerank, 4 passages (fair baseline) | 0.790 | 0.640 |
| **Hybrid + graph-guided hops, 4 passages (default)** | **0.870** | **0.680** |

Against the fair baseline at the same four passages: both-passages-in-context **+0.080 (CI +0.030 to +0.140)**, answer contains-gold **+0.040 (CI +0.010 to +0.080)**. Against the previous pipeline: **+0.140 (CI +0.080 to +0.210)** on retrieval; the answer gain (+0.050, CI -0.010 to +0.120) is positive but not conclusive. Putting the graph's facts (triples) into the prompt as well adds nothing, so the default sends passages only.

**Honest limits.**
- With perfect retrieval the previous generator (Qwen2.5-7B) reached 0.81 answer contains-gold on this benchmark (`evaluation/oracle_ceiling.py`), so answer scores were capped well below retrieval scores. The table above was measured with Qwen2.5-7B; with the current default (Qwen3.5-4B) the graph preset's answers on `hotpot_b` are 0.74 (see [Generator upgrade](#generator-upgrade-qwen35-4b-2026-11-19)); its ceiling has not been measured.
- The ranker's weights were fitted on a separate 200-question HotpotQA sample (5-fold cross-validated there: 0.700 to 0.765 at three passages, 0.795 to 0.880 at four). The numbers above are on fresh questions and agree with those estimates.
- The "page" signal uses a passage's leading title, as encyclopedia-style corpora have. For documents without titles or headings it contributes nothing and the rest of the ranker still applies; this is untested on such documents.
- It was a negative result first: an earlier graph (facts only, matched by substring) gave no gain at all (answer contains-gold 0.655 to 0.625). The fix came from stage-by-stage diagnosis (`evaluation/graph_diagnose.py`): the missing passage was usually already a candidate, and the problem was ranking, not finding.
- A dynamic context cutoff tuned on single-hop SQuAD hurts multi-hop badly (both passages 0.700 to 0.505), so it is off in the multi-hop presets. For single-hop workloads use `hybrid_rerank_dynamic`.
- Not yet measured: this graph pipeline on single-hop corpora; an independent-judge (RAGAS) score of the multi-hop answers.

## Citations and "I don't know"

An answer you cannot check, or a confident answer to a question the documents never address, is worse than no answer. Two mechanisms address that, both measured.

**Citations.** Every passage in the prompt is numbered (`<doc id="2">`), the model is told to cite the passages it used as `[2]`, and the chat stream's final `sources` event lists them with their number, file name and PDF page; the `cited` flag marks the ones the answer actually used. The server reads the `[n]` markers back out of the answer and checks that each number exists (an invented `[9]` is logged and not trusted). An answer that says "I don't know" lists no sources.

**"I don't know", in two layers.** (1) The prompt instructs the model to reply with one exact sentence when the combined documents do not contain what is needed. (2) A refusal *gate* runs before the model is called: if the best passage's cross-encoder score is below -9.0, the system answers "I don't know" itself (it was -6.0 until 2026-10-22; see the note under the table). The gate is on in the default preset (`hybrid_graph_chunks`) and off in the benchmark presets, so ablations stay comparable.

**With the current default (Qwen3.5-4B, prompt `enterprise_q35c`, 2026-11-19)** on the same 200 frozen questions: says "I don't know" to **86.7%** of the unanswerable ones (paired vs the 89.8% below: -0.031, CI -0.071 to 0.000, within noise), wrongly refuses **1.0%** of valid ones, and 92% of cited passages hold the answer on `hotpot_b`. The table below was measured with Qwen2.5-7B.

**How it was measured.** A benchmark of unanswerable questions was built from SQuAD (`prepare_unanswerable.py`): for about half of the answer passages, the passage is removed from the index while related passages (same article) stay, so a system that answers from loosely related text is caught. The gate's threshold was chosen on the dev version (`squad_dev_unans`; rule: refuse as many unanswerable questions as possible while wrongly refusing at most 5% of valid ones; the best passage's score separates the two groups with AUC 0.964), the prompt was revised once on dev and multi-hop tuning data, and the numbers below are from a **fresh set of 200 questions (98 unanswerable, 102 answerable) that played no part in any decision** (`squad_unans_b`). Judge-free, 95% bootstrap CIs.

| 200 fresh questions | Old prompt (no way to refuse) | New prompt | New prompt + gate at -6.0 | New prompt + gate at -9.0 (default) |
| :--- | :---: | :---: | :---: | :---: |
| Says "I don't know" when it should (98 unanswerable) | **0.0%** (answered all 98: every answer made up) | **89.8%** (83.7-94.9) | **92.9%** (86.7-96.9) | **89.8%** (83.7-94.9) |
| Wrongly refuses a valid question (102) | 0.0% | 3.9% (1.0-7.8) | 4.9% (1.0-9.8) | 4.9% (1.0-9.8) |
| Non-refused answers that cite a valid passage | n/a | 100% | 100% |
| Cited passages that really contain the answer passage | n/a | 91.3% | 89.5% |
| Answer correct (contains-gold) on answerable | 0.843 | 0.804 | 0.804 |

At -6.0 the gate alone refused 57% of the unanswerable questions (56 of 98) without calling the model at all, and refused none of the valid ones; at -9.0 it refuses 33% on its own and the model's own "I don't know" does the rest.

**Why the cutoff moved from -6.0 to -9.0 (2026-10-22).** In real use on a job-description PDF, a short question ("what is the package") was refused although the passage with the answer had been retrieved: the cross-encoder scored the best passage -8.8, while clearly off-topic questions scored about -11, so -6.0 (tuned on Wikipedia-style SQuAD text) was too strict there. Measured on the dev set (400 questions) with the same prompt: -6.0 refuses 90.0% of unanswerable questions and wrongly refuses 2.1% of valid ones; -9.0 refuses 86.1% and wrongly refuses 1.0%; with no cutoff at all 85.6% and 1.0% (the prompt does most of the refusing). On the fresh set above the false-refusal rate is the same at both cutoffs (4.9%) and the refusal rate is 3 points lower at -9.0, a difference inside the confidence intervals. HotpotQA answers were unchanged (contains-gold 0.62 at -6.0, 0.61 at -9.0). So -9.0 trades a little refusal strength for fewer wrongly refused short questions on real documents; it was chosen for that case and has no benchmark of real enterprise documents behind it yet. When the new system does answer, it is right as often as before (0.837 vs 0.843), and the drop in overall accuracy (-0.039, CI -0.088 to +0.010) is not statistically significant: it is the price of refusing instead of guessing.

**Honest limits.**
- **Multi-hop costs more.** On the 100 held-out HotpotQA questions the new prompt plus gate refuses 12; in 10 of those both needed passages were in the context, so about 10% of valid multi-hop questions are wrongly refused (the gate itself refused none). The first prompt version refused 21% and was revised to tell the model to combine documents. Answer accuracy moves 0.680 to 0.650 (-0.030, CI -0.090 to +0.030, not significant). Part of that drop is the model no longer guessing: when a needed passage was missing from the context, the old prompt was right only 31% of the time.
- Citation checks catch invented numbers, not subtle misattribution (a real number on a wrong sentence); about one in ten cited passages did not contain the answer passage.
- The gate's threshold was calibrated on SQuAD-style text with this cross-encoder; a different corpus or reranker needs it re-tuned (`python -m evaluation.tune_abstain`). Detection of "I don't know" is deliberately strict (the exact sentence, or an answer starting with "I don't know").
- The unanswerable questions are constructed (answer passage removed), not written by people to look answerable as in SQuAD 2.0, so real-world refusal quality may differ.

## Follow-up questions (multi-turn chat)

A follow-up like "what about its price?" means nothing to a search engine that cannot see the chat. The server rewrites it into a standalone question using the recent history ("What is the price of the Contoso acquisition?") and retrieves with that; the UI shows it as "Searched for: ...". Limits are enforced on the server: the rewriter sees at most the last 6 messages (3 turns) and the answer model the last 4 (2 turns), both capped at about 700 tokens, with old answers shortened to 600 characters (all configurable: `HISTORY_MAX_MESSAGES`, `HISTORY_GENERATION_MESSAGES`, `HISTORY_TOKEN_BUDGET`, `HISTORY_PER_MESSAGE_CHARS`). Client-supplied `system` messages are dropped, and history never affects access control.

**Optional: search as a tool (`CHAT_STRATEGY=agent`, off by default).** Instead of rewriting, the model is given one tool, `search_documents`, and must call it with the question made standalone and 1 to 3 search queries (one per thing the message asks about: "compare the refund policy with the warranty terms" becomes two searches). The server runs each query, interleaves the results so every topic keeps its best passage, and writes the answer from them; the UI shows the searches that ran. The tool's arguments are only search words: who is searching always comes from the login token, the arguments are validated (type, count, length), every call is audit-logged (as hashes), and a plan that fails (timeout, model error, unusable arguments) fails the turn with HTTP 503: there is deliberately no fallback to the rewrite strategy, because one hid that the model server had tool calling switched off. With `CHAT_STRATEGY=agent` the API also refuses to start if the model cannot make a tool call. It is one planning step, not a loop. It costs one extra model call per question. Measured on 100 hand-written multi-turn chats (below): it answers no better than the rewrite rule and takes about 1 s longer to decide, so it stays off.

**Measured on 100 hand-written multi-turn chats** (`python -m evaluation.conversation_eval`, 2026-11-17; written by a person, not by the model under test; pronoun follow-ups, topic switches, vague requests like 'tell me more', a refusal in the middle, and follow-ups whose answer is not in the documents). Every chat goes through the real chat code:

| Strategy | Answer contains gold (85 answerable) | Refuses exactly when it should (100) | Time to decide (p50) |
| :--- | :---: | :---: | :---: |
| Full question typed (upper bound) | 0.871 | 0.96 | 0.95 s |
| No rewriting | 0.682 | 0.83 | 1.06 s |
| **Rewrite when needed + retry (default)** | **0.871** | **0.94** | 1.36 s |
| Model plans the searches (agent) | 0.824 | 0.94 | 2.40 s |

Without rewriting, answers drop by 0.19 (95% CI -0.28 to -0.09), mostly on vague requests (0.80 vs 0.13). The default reaches the typed-question ceiling on this set, so the set cannot show gains above it; a harder, fresh set is the next step before claiming more.

Measured on 332 synthetic follow-up chats from the SQuAD dev set (`python -m evaluation.followup`; retrieval metrics are exact, no LLM judge):

| Query used for retrieval | Recall@3 | MRR |
| :--- | :---: | :---: |
| Original standalone question (upper bound) | 0.958 (0.937-0.979) | 0.938 |
| **Raw follow-up, no rewriting** | **0.777** (0.732-0.819) | 0.720 |
| Follow-up rewritten from history | **0.952** (0.928-0.973) | 0.931 |

Rewriting raises recall@3 by +0.175 (95% CI +0.136 to +0.217) and is statistically indistinguishable from the original question (difference 0.006, CI -0.015 to +0.027). The rewrite costs about 250 ms (p50; p95 370 ms) once per follow-up and is skipped for a first question. Caveats: the same model writes the test follow-ups and performs the rewrite, and some generated follow-ups drift slightly in meaning, so treat this as a strong sanity check rather than a final benchmark. If a follow-up needs rewriting and the rewrite fails or times out, the request fails with HTTP 503 instead of quietly searching with the raw follow-up (see 'No silent fallbacks' under [Chat Completions](API.md#3-chat-completions-sse-streaming) in the API reference).

## Results: SQuAD v1.1 held-out test set (n=100, generator Qwen2.5-7B-AWQ)

Judge-free metrics (exact; mean, 95% bootstrap CI in the result files):

| Config | Recall@3 | MRR | Answer contains gold | Exact context precision | Context words |
| :--- | :---: | :---: | :---: | :---: | :---: |
| dense only | 0.970 | 0.900 | 0.860 | 0.323 | 397 |
| + cross-encoder rerank | **1.000** | **0.967** | **0.880** | 0.333 | 410 |
| + rerank, dynamic context | 0.990 | 0.962 | **0.900** | **0.910** | **158** |
| + rerank, dynamic context, 10 candidates ("fast") | 0.990 | 0.968 | 0.890 | **0.910** | **156** |
| + rerank + knowledge graph | 1.000 | 0.967 | 0.870 | n/a (run predates the metric) | n/a |

RAGAS, scored by an **independent judge** (Llama-3.1-8B-Instruct-AWQ, a different model family from the generator; mean with 95% CI):

| Config | Context precision | Context recall | Faithfulness | Answer relevancy |
| :--- | :---: | :---: | :---: | :---: |
| dense only | 0.921 (0.88-0.96) | 0.881 (0.83-0.93) | 0.792 (0.74-0.85) | 0.770 (0.73-0.81) |
| + rerank | **0.965** (0.94-0.99) | 0.879 (0.83-0.93) | 0.794 (0.74-0.84) | 0.776 (0.74-0.82) |
| + rerank, dynamic context | 0.977 (0.95-0.99) | 0.867 (0.81-0.92) | 0.809 (0.76-0.86) | 0.791 (0.75-0.83) |
| + rerank, dynamic context, 10 candidates ("fast") | **0.983** (0.96-1.00) | 0.868 (0.81-0.92) | 0.833 (0.79-0.88) | 0.796 (0.76-0.83) |
| + rerank + graph facts (earlier, facts-only graph; superseded, see Multi-hop retrieval) | 0.840 (0.81-0.87) | 0.872 (0.82-0.92) | **0.871** (0.82-0.92) | 0.790 (0.75-0.83) |

What the paired per-question comparisons show (95% CI excludes 0 unless noted):
- **Reranking helps:** +0.067 MRR (exact), +0.035 RAGAS precision. Recall@3 reaches 1.00. It costs about 300-400 ms per query on CPU.
- **Dynamic context keeps quality and cuts cost.** The reranker's score decides how many passages to send (the best one plus any within 4 points of it), tuned on a separate dev set. Context drops from 410 to about 157 words and exact precision rises from 0.33 to 0.91, with answer correctness unchanged (contains-gold 0.88 to 0.90) and recall@3 0.99 vs 1.00 (one question). Paired RAGAS differences vs rerank-only: precision +0.012 ("dynamic") and +0.019 ("fast"), significant; recall, faithfulness and relevancy unchanged within noise. Speed (same session): retrieval about 310 ms to about 125 ms for the 10-candidate "fast" preset, and answer generation 1,678 ms to 762-886 ms because the prompt is shorter. The "fast" preset costs about 0.012 recall on the dev set.
- **The graph changes judged faithfulness and precision, not correctness.** Versus rerank-only: faithfulness +0.077 (CI +0.022 to +0.134), precision -0.124, while recall, relevancy and answer correctness do not move (contains-gold -0.01, CI -0.06 to +0.03). Graph facts contained the gold answer for 36 of 100 questions, but the retrieved passages already contained it. SQuAD is single-hop, so it cannot show a graph benefit; the multi-hop benchmark (HotpotQA, below) is where the graph is tested.
- **RAGAS faithfulness is pessimistic here.** We hand-labelled 30 answers: humans judged 93% correct and 93% fully supported by the retrieved passage, while the 8B judge's faithfulness is 0.79. The judge agreed with the human 'supported' label on only 50% of items (it flagged 15 supported answers as unsupported and never passed a bad one). Treat the RAGAS numbers as a conservative lower bound, and trust differences between configs only where answer correctness agrees (the graph's judged-faithfulness gain does not coincide with any gain in correctness).
- **Retrieval is saturated on this set:** the gold passage is already in the top 3 for 97% of questions before reranking. The harder 400-question dev set (`squad_dev`, used for tuning, never reported) has more headroom.

An earlier version of this README showed 0.9695 / 1.000 and a "vector-only baseline"; neither could be reproduced and both were removed. The earlier self-judged run (judge = generator) gave precision 0.50, a reminder of how much the judge model matters.

Reproduce: `python -m evaluation.generate --dataset squad --config <dense_only|dense_rerank|full>` then `python -m evaluation.judge --run-dir <dir> --judge-model <model>`; raw files are in `backend/evaluation/results/`.

## Hybrid retrieval and the embedder choice

SQuAD questions over a small corpus are almost too easy to retrieve (the 700-passage dev corpus already gives recall@3 near 1.0), which hides differences between retrieval methods. So the retrieval comparisons use the same 400 dev questions over a **10,000-passage corpus** (`squad_dev_xl`: every validation passage plus seeded training passages as distractors). Metrics are exact (the gold passage must be in the top k; no LLM judge); `python -m evaluation.retrieval_bench` reproduces the table.

| 400 dev questions, 9,348 chunks | hit@1 | hit@3 | recall@20 |
| :--- | :---: | :---: | :---: |
| MiniLM dense only (previous retriever) | 0.570 | 0.740 | 0.892 |
| BM25 keywords only | 0.715 | 0.838 | 0.943 |
| MiniLM + BM25, fused (RRF) | 0.660 | 0.853 | 0.970 |
| e5-base-v2 dense (best of 6 embedders tested) | 0.725 | 0.858 | 0.953 |
| e5-base-v2 + BM25 | 0.772 | 0.892 | 0.978 |

The pipeline always re-scores the candidates with the cross-encoder, and that is the number that matters. Measured through the real Qdrant pipeline (paired, same questions):

| Final retrieval (after rerank) | dense (before) | **hybrid (now)** | difference (95% CI) |
| :--- | :---: | :---: | :---: |
| hit@1 | 0.790 | **0.848** | +0.058 (+0.035 to +0.083) |
| hit@3 (what the model sees) | 0.858 | **0.927** | +0.070 (+0.045 to +0.098) |
| MRR | 0.822 | **0.885** | +0.063 (+0.041 to +0.088) |
| candidate pool recall@20 | 0.892 | **0.975** | +0.083 (+0.058 to +0.113) |

With the dynamic cutoff on top (`hybrid_rerank_dynamic`) the same gain holds and exact context precision rises from 0.29 to 0.73 with about half the context words. On the frozen test set (100 questions, a small and easy corpus) hybrid is neutral to slightly positive (recall@3 before rerank 0.970 to 1.000; unchanged after), as expected when there is little to improve.

**A stronger embedder was tested and rejected.** After hybrid search plus the reranker, e5-base-v2 and e5-small-v2 are statistically identical to MiniLM (difference +0.000, CI -0.007 to +0.007), while embedding about 6.5x (base) slower on CPU, so MiniLM stays. Costs: hybrid adds about 120 ms p50 retrieval latency in this single-process embedded benchmark, and the index stores one extra sparse vector per chunk.

## Normal chat and deep mode side by side

Deep mode (optional, off by default) reads 8 passages, searches once more for a missing fact and reads the evidence before answering.

| | Normal chat (baseline) | Deep mode |
| :--- | :--- | :--- |
| Model | Qwen3.5-4B | Qwen3.5-4B |
| Correct, 300 multi-hop questions (hand-graded) | 81.0% | **86.3%** (+5.3 points, 95% CI +1.3 to +9.7) |
| All the evidence found | 87.7% | **98.7%** |
| First word, 1 user (median) | about 0.5 to 1.8 s | about 7 s |
| First word, 20 users at once (median / p95) | about 6 to 7 s / 10 to 11 s | 75 s / 93 s |

HotpotQA: 200 development questions, which deep mode was designed on, and 100 others (86% against 81%; too few questions to be conclusive alone, CI -1 to +12). Unclear answers were graded by hand, not blind. Both setups used the knowledge graph, as in the app. Deep mode without the graph scored 86.7% on the same questions, so the graph shows no measurable gain on top of deep mode (-0.3 points, CI -3.0 to +2.0). The control, normal search showing 8 passages (without the graph), scored 84.3%, so part of the gain comes from reading more text. In the 20-user row every user is in deep mode; other work ran on the laptop during part of that test. Refusals (measured without the graph): deep mode said "I don't know" to 171 of 209 unanswerable questions and wrongly to 1 of 191 answerable ones.

### Evidence recall, step by step

Evidence recall is the share of questions where every passage needed for the answer reaches the model. Same 300 HotpotQA questions for all three stages.

| Stage | Setup | Evidence recall | Gain over the stage before (95% CI) |
| :--- | :--- | :--- | :--- |
| Baseline | Hybrid search + re-ranker, no graph, 4 passages | 79.3% | |
| Fast mode (default) | + knowledge graph, 4 passages | 87.7% | +8.3 points (+5.3 to +11.7) |
| Deep mode (optional) | + one follow-up search, 8 to 10 passages | **98.7%** | +11.0 points (+7.7 to +14.7) |

Baseline to deep mode: +19.3 points (CI +15.0 to +24.0). Deep mode reaches 98.3% without the graph, so its gain comes from the follow-up search and the extra passages. Baseline runs: `hybrid_rerank_k4`, `*dev200` and `*rerun_20261117`.
