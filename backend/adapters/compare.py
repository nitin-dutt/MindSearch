"""Evaluation adapter: normal path against deep mode, on ONE index and ONE graph build (alignment_plan AGENT-02).

    python -m adapters.compare --dataset hotpot --config hybrid_graph_chunks --reset-graph     # WIPES Neo4j, back it up first
    python -m adapters.compare --dataset hotpot --config hybrid_rerank_k4 --no-generate        # no graph; deep still needs vLLM

Setups:
  fast        the pipeline as it is: THE BASELINE (the live app: hybrid_graph_chunks, 4 passages)
  fast_more   optional control, not a product path: the pipeline with as many passages as deep mode starts from. Without it, a gain that only comes from showing the model more
              text would look like a gain from the agent
  deep        the agent loop (deep_search.py)

It drives the functions of evaluation.generate, so retrieval and answer numbers mean the same as in every earlier run, and adds:
  correct           `contains_gold` with its known mistakes fixed (see is_correct); a failed question counts as wrong,
                    and so does an answer that ends in "I don't know", even if it mentions the gold answer on the way
  evidence_full     every gold passage is among the passages shown to the model, however many those are
  first_word_ms     search + checks + the model's first word, one question at a time unless --concurrency is raised. Setups run one
                    after the other and vLLM caches repeated prompt starts, so later setups may look slightly faster
  checker           does "not enough evidence" agree with the gold passages?

Decision rule, fixed before the first run: deep mode is worth offering only if `correct` beats BOTH fast and fast_more with a 95% CI
above 0 on questions never used for tuning, and refusals of unanswerable questions do not drop.
"""
import argparse
import asyncio
import json
import os
import re
import sys
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from evaluation import metrics as M

ARMS = ("fast", "fast_more", "deep")
_NUMBERS = {w: str(n) for n, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen "
    "twenty".split())}


# ------------------------------------------------------------------ scoring

def _words(text):
    text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    text = re.sub(r"['’]s\b", "", text)                     # "Beyonce's album" names Beyonce
    return [_NUMBERS.get(w, w) for w in M.normalize_answer(re.sub(r"[-–—/]", " ", re.sub(r"\[\d+(?:\s*,\s*\d+)*\]", " ", text))).split()]


def _has(words, part):
    return any(words[i:i + len(part)] == part for i in range(len(words) - len(part) + 1)) if part else False


def is_correct(answer: str, gold: str) -> float:
    """1.0 if the answer states the gold answer. Differences from metrics.contains_gold:
      * whole words only ("no" is not found inside "known")
      * "ten" = "10", accents, hyphens and a possessive 's do not matter, [1] citation marks are not numbers
      * a three- or four-word name may leave out its middle names ("Linda Ronstadt" for "Linda Maria Ronstadt")
    Still a string rule: a correct answer in other words counts as wrong, equally for every setup."""
    a, g = _words(answer), _words(gold)
    if _has(a, g):
        return 1.0
    raw = gold.split()
    is_name = 3 <= len(raw) <= 4 and all(re.fullmatch(r"[^\W\d_][\w.'’-]*", w) and w[0].isupper() for w in raw)
    return 1.0 if is_name and len(g) == len(raw) and _has(a, [g[0], g[-1]]) else 0.0


def score(rec, trace, search_ms, error):
    """Add this adapter's fields to one record made by evaluation.generate."""
    covers, n_gold = rec["final_covers"], rec["n_gold"]
    answerable = rec.get("answerable", True)

    def full(n):
        return 1.0 if len({g for c in covers[:n] for g in c}) == n_gold else 0.0
    rec["error"], rec["search_ms"] = error, search_ms
    rec["model_calls"] = trace.get("model_calls", len(trace.get("verdicts", []))) + (1 if rec.get("gen_ms") is not None else 0)
    rec["searches"] = trace.get("searches", [rec["question"]])
    rec["evidence_full"] = full(len(covers)) if answerable else None
    if error:
        rec["failed"], rec["abstained"], rec["abstained_n"] = True, False, 0.0
    if "answer" in rec:
        rec["correct"] = (0.0 if rec["failed"] or rec["abstained"] else is_correct(rec["answer"], rec["ground_truth"])) if answerable else None
        rec["first_word_ms"] = search_ms + rec["ttft_ms"] if rec.get("ttft_ms") is not None else None
    if trace:
        rec["trace"] = trace
        if answerable and trace["verdicts"]:
            rec["first_search_full"] = full(trace["passages_after_search"][0])
            rec["checker_said_enough"] = trace["verdicts"][0]


def checker_report(records):
    """How good the first "is this enough?" verdict is, with the gold passages as the truth."""
    rows = [r for r in records if "checker_said_enough" in r]
    if not rows:
        return None
    asked_more = [r for r in rows if not r["checker_said_enough"]]
    incomplete = [r for r in rows if not r["first_search_full"]]
    both = sum(1 for r in asked_more if not r["first_search_full"])
    return {"n": len(rows), "asked_for_more": len(asked_more), "really_incomplete": len(incomplete),
            "precision": both / len(asked_more) if asked_more else None, "recall": both / len(incomplete) if incomplete else None,
            "completed_by_follow_up": sum(1 for r in incomplete if r["evidence_full"])}


def summarize(records):
    out = {"n": len(records), "errors": sum(1 for r in records if r["error"]),
           **M.summarize(records, ["correct", "evidence_full"])}
    unanswerable = [r for r in records if not r.get("answerable", True)]
    if unanswerable and "answer" in records[0]:
        out["refused_unanswerable"] = M.summarize(unanswerable, ["abstained_n"])["abstained_n"]
    for key in ("search_ms", "first_word_ms"):
        out[key] = {"p50": M.percentile([r.get(key) for r in records], 0.5), "p95": M.percentile([r.get(key) for r in records], 0.95)}
    for key in ("model_calls", "context_words"):
        out[key] = sum(r[key] for r in records) / len(records)
    out["searches"] = sum(len(r["searches"]) for r in records) / len(records)
    out["checker"] = checker_report(records)
    return out


# ------------------------------------------------------------------ running

class Recorder:
    """Passes `retrieve` through and notes the wall-clock time, the agent's trace and a failed check, in question order. A failed
    question gives an empty result so the run goes on; score() then marks it failed and wrong, never as a refusal."""

    def __init__(self, rag):
        self._rag, self.notes, self._ready = rag, [], {}

    def __getattr__(self, name):
        if name == "_rag":
            raise AttributeError(name)
        return getattr(self._rag, name)

    def prefetch(self, queries, workers):
        """Run the searches in parallel; `retrieve` then hands them out in question order."""
        with ThreadPoolExecutor(workers) as pool:
            user = self._rag.policy.superuser()
            self._ready = dict(zip(queries, pool.map(lambda q: self._search(q, user), queries), strict=True))

    def retrieve(self, query, user, doc_ids=None):
        result, note = self._ready.get(query) or self._search(query, user, doc_ids)
        self.notes.append(note)
        return result

    def _search(self, query, user, doc_ids=None):
        from llm import LLMError
        from rag_pipeline import RetrievalResult
        t0, error = time.perf_counter(), None
        try:
            result = self._rag.retrieve(query, user, **({"doc_ids": doc_ids} if doc_ids else {}))
        except LLMError as e:
            result, error = RetrievalResult(), str(e)
        return result, (getattr(result, "trace", {}), (time.perf_counter() - t0) * 1000, error)


def run_arm(rag, items, generate, concurrency, search_workers=1):
    from evaluation.generate import generate_all, retrieve_all
    recorder = Recorder(rag)
    if search_workers > 1:
        recorder.prefetch([i["question"] for i in items], search_workers)
    records = retrieve_all(recorder, items)
    if generate:
        asyncio.run(generate_all(rag, records, concurrency))
    for rec, note in zip(records, recorder.notes, strict=True):
        score(rec, *note)
    return records


def differences(runs, metric):
    """Paired difference deep - other, per question, with a 95% CI."""
    out = {}
    for other in ("fast", "fast_more"):
        if "deep" in runs and other in runs:
            diff, lo, hi, n = M.paired_bootstrap_diff([r.get(metric) for r in runs["deep"]], [r.get(metric) for r in runs[other]])
            out[f"deep - {other}"] = {"diff": diff, "ci_low": lo, "ci_high": hi, "n": n}
    return out


def table(summaries):
    def num(v, digits=0):
        return "n/a" if v is None else f"{v:.{digits}f}"
    lines = ["| Setup | Correct | All evidence | Refused unanswerable | First word p50 / p95 (ms) | Model calls | Context words | Errors |",
             "|---|---|---|---|---|---|---|---|"]
    for name, s in summaries.items():
        lines.append(f"| {name} | {num(s['correct']['mean'], 3)} | {num(s['evidence_full']['mean'], 3)} | "
                     f"{num(s.get('refused_unanswerable', {}).get('mean'), 3)} | {num(s['first_word_ms']['p50'])} / {num(s['first_word_ms']['p95'])} | "
                     f"{num(s['model_calls'], 2)} | {num(s['context_words'])} | {s['errors']} |")
    return "\n".join(lines)


def main():
    from adapters.deep_search import DeepSearch
    from evaluation.datasets import DATASETS, load_dataset
    from evaluation.generate import RESULTS_DIR, build_graph, build_pipeline, git_info
    from pipeline_config import PRESETS, get_preset
    from settings import get_settings

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--config", default="hybrid_graph_chunks", choices=list(PRESETS))
    ap.add_argument("--arms", nargs="+", default=["fast", "deep"], choices=ARMS, help="fast = baseline; add fast_more for the control")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--concurrency", type=int, default=1, help="parallel answers; above 1 the first-word times include waiting")
    ap.add_argument("--max-passages", type=int, default=8, help="passages fast_more shows and deep mode starts from")
    ap.add_argument("--search-workers", type=int, default=1, help="deep searches run in parallel; above 1 search and first-word times include waiting")
    ap.add_argument("--no-generate", action="store_true")
    ap.add_argument("--reset-graph", action="store_true", help="REQUIRED for graph configs: WIPES ALL Neo4j DATA")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    cfg = get_preset(args.config)
    if cfg.use_graph and not args.reset_graph:
        sys.exit(f"Config '{cfg.name}' uses the knowledge graph. Re-run with --reset-graph to confirm that ALL Neo4j data may be wiped.")
    corpus, items = load_dataset(args.dataset, args.limit)
    rag, _, index = build_pipeline(args.dataset, corpus, cfg)
    graph = build_graph(rag, corpus) if cfg.use_graph else None
    rag.retrieve(items[0]["question"], rag.policy.superuser())        # warm-up, so the first setup does not pay for loading models

    base, runs = rag.config, {}
    for arm in args.arms:
        print(f"== {arm}")
        rag.config = base.with_overrides(final_k=args.max_passages) if arm == "fast_more" else base
        runs[arm] = run_arm(DeepSearch(rag, first_passages=args.max_passages) if arm == "deep" else rag, items, not args.no_generate,
                            args.concurrency, args.search_workers if arm == "deep" else 1)
    rag.config = base

    summaries = {arm: summarize(r) for arm, r in runs.items()}
    summary = {"arms": summaries, "differences": {m: differences(runs, m) for m in ("correct", "evidence_full", "ans_contains_gold")}}
    print("\n" + table(summaries) + "\n\n" + json.dumps(summary["differences"], indent=2))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = os.path.join(RESULTS_DIR, f"compare__{args.dataset}__{cfg.name}__{stamp}" + (f"__{args.tag}" if args.tag else ""))
    os.makedirs(run_dir)
    meta = {"dataset": args.dataset, "n_questions": len(items), "config": base.to_dict(), "args": vars(args), "index": index, "graph": graph,
            "git": git_info(), "settings": get_settings().describe()}
    for name, data in (("summary", summary), ("meta", meta)):
        with open(os.path.join(run_dir, f"{name}.json"), "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    for arm, records in runs.items():
        with open(os.path.join(run_dir, f"{arm}.jsonl"), "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    print(f"\nSaved {run_dir}")


if __name__ == "__main__":
    main()
