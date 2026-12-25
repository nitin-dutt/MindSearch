"""The adapters around the pipeline (alignment_plan AGENT-01..03), with fake models: no GPU, no databases."""
import re
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

import api  # noqa: E402
from adapters import compare  # noqa: E402
from adapters.api_client import MindSearchClient, MindSearchError  # noqa: E402
from adapters.deep_search import (  # noqa: E402
    PLAN_FIELDS, READ_FIELDS, DeepSearch, EvidenceReader, parse_reply, reply_format)
from audit import AuditLog  # noqa: E402
from llm import LLMError  # noqa: E402
from pipeline_config import PipelineConfig  # noqa: E402
from rag_pipeline import RetrievalResult  # noqa: E402
from test_api import SECRET, env  # noqa: E402,F401  (env is a fixture)

USER = SimpleNamespace(id="staff", rank=1)


def passages(*names):
    return [{"chunk": f"text {n}", "doc_id": "d", "chunk_index": n, "score": 1.0} for n in names]


class FakeRag:
    def __init__(self, found, weak=False):
        self.found, self.weak, self.calls, self.registry = found, weak, [], "the registry"
        self.config, self.widths = PipelineConfig(name="t", final_k=4), []

    def retrieve(self, query, user, doc_ids=None):
        self.calls.append((query, user, doc_ids))
        self.widths.append(self.config.final_k)
        chunks = passages(*self.found.get(query, []))
        return RetrievalResult(chunks=chunks, dense_pool=[c["chunk"] for c in chunks], timings_ms={"graph": 5.0})

    def should_abstain(self, result):
        return self.weak


def reader(*replies):
    """The model steps with these replies in order; `.asked` holds (which step, prompt)."""
    replies, asked = list(replies), []

    def complete(messages, names):
        asked.append((names, messages[1]["content"]))
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        assert not reply.startswith("WHO") or parse_reply(reply, names)
        return reply, 10
    r = EvidenceReader(complete)
    r.asked = asked
    return r


def more(query):
    return f"WHO: x\nMISSING: something\nSEARCH: {query}"


ENOUGH = "WHO: x\nMISSING: NOTHING\nSEARCH: NONE"
FOUND = "WHO: Tupelo [1]\nFACT: seat of <b>Lee</b> County [2]\nANSWER: Lee County\nCHECK: YES"
UNSURE = "WHO: x\nFACT: something similar\nANSWER: a guess\nCHECK: NO"


# ------------------------------------------------------------------ the loop

def test_nothing_missing_means_one_wide_search_then_a_reading():
    rag, read = FakeRag({"q": [1, 2]}), reader(ENOUGH, FOUND)
    r = DeepSearch(rag, read).retrieve("q", USER)
    assert len(rag.calls) == 1 and [n for n, _ in read.asked] == [PLAN_FIELDS, READ_FIELDS] and rag.widths == [8]
    assert r.trace["stop"] == "sufficient" and r.trace["model_calls"] == 2 and rag.config.final_k == 4      # the normal path keeps its 4
    assert r.to_context()[-1].startswith("<kg_fact>Notes from a first reading") and "&lt;b&gt;Lee" in r.to_context()[-1]
    assert [s["chunk_index"] for s in r.chunks] == [1, 2]                # the note is never a source


@pytest.mark.parametrize("reply", [UNSURE, FOUND.replace("Lee County\n", "MISSING\n")])
def test_an_unconfirmed_answer_leaves_no_note(reply):
    r = DeepSearch(FakeRag({"q": [1]}), reader(ENOUGH, reply)).retrieve("q", USER)
    assert r.trace["note"] == "" and len(r.to_context()) == 1


def test_missing_evidence_is_searched_and_added_behind_what_was_found():
    rag = FakeRag({"q": [1, 2], "Tupelo county": [2, 3, 4, 5]})
    read = reader(more("'Tupelo  county'"), FOUND)                       # one follow-up search by default, then straight to reading
    r = DeepSearch(rag, read).retrieve("q", USER)
    assert [c["chunk_index"] for c in r.chunks] == [1, 2, 3, 4]          # no repeat of 2, at most two new ones
    assert r.trace["passages_after_search"] == [2, 4] and r.trace["check_tokens"] == 20 and r.trace["verdicts"] == [False]
    assert r.dense_pool == ["text 1", "text 2", "text 3", "text 4", "text 5"] and r.timings_ms["graph"] == 10.0
    assert r.trace["stop"] == "search_limit" and read.asked[1][0] == READ_FIELDS and "text 4" in read.asked[1][1]


def test_the_loop_stops_at_its_limits():
    rag = FakeRag({"q": [1, 2, 3], "a": [4, 5], "b": [6, 7]})
    read = reader(more("a"), more("b"), UNSURE)
    r = DeepSearch(rag, read, max_extra_searches=2, max_passages=6).retrieve("q", USER)
    assert "already done: q | a" in read.asked[1][1]                     # the planner is told what was searched
    assert r.trace["stop"] == "search_limit" and len(rag.calls) == 3 and len(r.chunks) == 6


def test_a_repeated_search_ends_the_loop():
    rag = FakeRag({"q": [1]})
    assert DeepSearch(rag, reader(more("Q"), UNSURE)).retrieve("q", USER).trace["stop"] == "no_new_search"
    assert len(rag.calls) == 1


@pytest.mark.parametrize("rag", [FakeRag({}), FakeRag({"q": [1]}, weak=True)])
def test_what_the_core_refuses_is_refused_without_a_model_call(rag):
    read = reader()
    assert DeepSearch(rag, read).retrieve("q", USER).trace["stop"] == "nothing_usable" and not read.asked


def test_every_search_runs_as_the_caller_with_the_callers_scope():
    rag = FakeRag({"q": [1], "salaries of everyone": [9]})
    DeepSearch(rag, reader(more("salaries of everyone"), UNSURE)).retrieve("q", USER, doc_ids=["mine"])
    assert [(u, d) for _, u, d in rag.calls] == [(USER, ["mine"])] * 2


@pytest.mark.parametrize("reply", ["no format", "", "WHO: x\nSEARCH: y", more("x" * 201), RuntimeError("secret-host down")])
def test_a_failed_step_is_loud(reply, tmp_path):
    audit = AuditLog(str(tmp_path / "a.jsonl"))
    with pytest.raises(LLMError) as e:
        DeepSearch(FakeRag({"q": [1]}), reader(reply), audit=audit).retrieve("q", USER)
    assert "secret-host" not in str(e.value)
    assert "deep_search_failed" in open(audit.path, encoding="utf-8").read()


def test_the_format_given_to_the_model_server_is_the_one_the_parser_accepts():
    assert re.fullmatch(reply_format(PLAN_FIELDS), ENOUGH) and re.fullmatch(reply_format(READ_FIELDS), FOUND)
    assert not re.fullmatch(reply_format(READ_FIELDS), FOUND.replace("YES", "maybe"))


def test_everything_else_is_the_wrapped_pipeline():
    assert DeepSearch(FakeRag({}), reader()).registry == "the registry"


# ------------------------------------------------------------------ the `deep` flag of the chat endpoint

@pytest.fixture
def deep(env, tmp_path):  # noqa: F811
    def make(*replies):
        rag = FakeRag({"what is it?": [1], "missing": [2]})
        rag.policy, rag.tokens = env.rag.policy, ("It is ", "blue [1].")
        rag.registry = SimpleNamespace(filenames=lambda ids: {i: "f.pdf" for i in ids}, list=lambda user: [])

        async def stream_answer(query, context, history=None, today=None):
            rag.context = context
            for t in rag.tokens:
                yield t
        rag.stream_answer = stream_answer
        check = reader(*replies)
        app = api.create_app(rag, env.store, SECRET, audit=AuditLog(str(tmp_path / "deep.jsonl")), deep_reader=check, upload_dir=str(tmp_path / "up2"))
        return TestClient(app), rag, check
    return make


BODY = {"messages": [{"role": "user", "content": "what is it?"}]}
DEEP = {**BODY, "deep": True}


def test_deep_mode_runs_only_when_the_request_asks_for_it(env, deep):  # noqa: F811
    client, rag, check = deep(more("missing"), UNSURE)
    headers = env.login("staff")
    normal = client.post("/v1/chat/completions", json=BODY, headers=headers)
    assert normal.status_code == 200 and len(rag.calls) == 1 and not check.asked      # the normal path never runs a model step
    r = client.post("/v1/chat/completions", json=DEEP, headers=headers)
    assert r.status_code == 200 and "blue" in r.text and len(rag.context) == 2
    assert {u.id for _, u, _ in rag.calls} == {"staff"}


def test_deep_needs_a_login_and_keeps_the_chosen_file(env, deep):  # noqa: F811
    client, rag, _ = deep(more("missing"), UNSURE)
    assert client.post("/v1/chat/completions", json=DEEP).status_code == 401 and not rag.calls
    client.post("/v1/chat/completions", json={**DEEP, "doc_ids": ["mine"]}, headers=env.login("staff"))
    assert [d for _, _, d in rag.calls] == [["mine"], ["mine"]]


def test_a_failed_step_is_a_503(env, deep):  # noqa: F811
    client, _, _ = deep("no format")
    assert client.post("/v1/chat/completions", json=DEEP, headers=env.login("staff")).status_code == 503


# ------------------------------------------------------------------ the evaluation adapter

@pytest.mark.parametrize("answer, gold, expected", [
    ("Linda Ronstadt recorded it [1].", "Linda Maria Ronstadt", 1), ("It had 10 episodes [4].", "ten episodes", 1),
    ("The answer is not known.", "no", 0), ("No, they did not [1].", "no", 1), ("It is in Beyonce's album", "Beyoncé", 1),
    ("The series is set in England.", "North West England", 0), ("Matt Battaglia", "Scott Adkins", 0), ("It was 1940 [10].", "10", 0),
    ("the new city", "New York City", 1), ("anything", "!!", 0)])
def test_is_correct(answer, gold, expected):
    """'the new city' for 'New York City' is the known price of the middle-name rule; it is listed so nobody is surprised."""
    assert compare.is_correct(answer, gold) == expected


def record(**kw):
    return {"id": "1", "question": "q", "ground_truth": "blue", "n_gold": 2, "answerable": True, "final_covers": [[0], [], [1]],
            "answer": "It is blue", "failed": False, "abstained": False, "gen_ms": 5, "ttft_ms": 50, "context_words": 9, **kw}


TRACE = {"searches": ["q", "x"], "passages_after_search": [2, 3], "verdicts": [False, True], "stop": "sufficient", "check_tokens": 5}


def test_scores_say_what_each_step_contributed():
    rec = record()
    compare.score(rec, TRACE, 100.0, None)
    assert (rec["correct"], rec["evidence_full"], rec["first_search_full"], rec["model_calls"], rec["first_word_ms"]) == (1.0, 1.0, 0.0, 3, 150.0)
    s = compare.summarize([rec])
    assert s["checker"] == {"n": 1, "asked_for_more": 1, "really_incomplete": 1, "precision": 1.0, "recall": 1.0, "completed_by_follow_up": 1}
    assert "| deep | 1.000 | 1.000 | n/a | 150 / 150 | 3.00 | 9 | 0 |" in compare.table({"deep": s})


def test_a_failed_question_counts_as_wrong_and_never_as_a_refusal():
    rec = record(final_covers=[], abstained=True, answer="", gen_ms=None, ttft_ms=None)
    compare.score(rec, {}, 100.0, "the evidence check failed")
    assert rec["correct"] == 0.0 and rec["failed"] and not rec["abstained"] and compare.summarize([rec])["errors"] == 1


def test_a_run_goes_through_the_existing_harness():
    class Rag(FakeRag):
        policy = SimpleNamespace(superuser=lambda: USER)

        async def stream_answer(self, query, context, history=None, today=None):
            yield "It is blue"
    items = [{"id": str(i), "question": q, "ground_truth": "blue", "gold_passages": ["text 1", "text 2"]} for i, q in enumerate(["q", "broken"])]
    rag = Rag({"q": [1], "x": [2], "broken": [1]})
    deep_rag = DeepSearch(rag, reader(more("x"), FOUND, "no format"))
    ok, broken = compare.run_arm(deep_rag, items, True, 1)
    assert ok["correct"] == 1.0 and ok["evidence_full"] == 1.0 and ok["first_search_full"] == 0.0
    assert broken["error"] and broken["correct"] == 0.0
    rag.found = {"q": [1], "broken": [2]}
    ahead = compare.run_arm(rag, items, False, 1, search_workers=2)      # parallel searches keep the question order
    assert [r["contexts"] for r in ahead] == [['<doc id="1">text 1</doc>'], ['<doc id="1">text 2</doc>']]
    fast = compare.run_arm(rag, items, True, 1)
    assert fast[0]["evidence_full"] == 0.0 and "trace" not in fast[0]
    assert compare.differences({"fast": fast, "deep": [ok, broken]}, "evidence_full")["deep - fast"]["n"] == 2


# ------------------------------------------------------------------ the client behind the MCP tools

class Session:
    """requests.Session over the FastAPI test client."""
    def __init__(self, client):
        self.client, self.paths = client, []

    def request(self, method, url, timeout=None, **kw):
        self.paths.append(url.removeprefix("http://ms"))
        return self.client.request(method, self.paths[-1], **kw)


def test_the_client_asks_as_its_own_user_and_logs_in_again_when_the_token_expires(deep):
    client, rag, _ = deep(ENOUGH, UNSURE)
    ms = MindSearchClient("http://ms/", "staff", "pw-staff", session=Session(client))
    out = ms.ask("what is it?")
    assert out["answer"] == "It is blue [1]." and out["outcome"] == "answered" and [s["filename"] for s in out["sources"]] == ["f.pdf"]
    ms._token = "expired"
    assert ms.ask("what is it?", deep=True)["answer"] == "It is blue [1]."
    assert {u.id for _, u, _ in rag.calls} == {"staff"} and ms.list_documents() == []


def test_the_client_fails_clearly_and_keeps_the_password_out_of_errors(deep, monkeypatch):
    client, _, _ = deep()
    with pytest.raises(MindSearchError) as e:
        MindSearchClient("http://ms", "staff", "wrong-pw", session=Session(client)).ask("q")
    assert "wrong-pw" not in str(e.value) and "401" in str(e.value)
    ms = MindSearchClient("http://ms", "staff", "pw-staff", session=Session(client))
    with pytest.raises(MindSearchError):
        ms.read_passages("../../v1/me")
    assert ms.session.paths == []
    monkeypatch.delenv("MINDSEARCH_USER", raising=False)
    with pytest.raises(MindSearchError, match="MINDSEARCH_USER"):
        MindSearchClient.from_env()
