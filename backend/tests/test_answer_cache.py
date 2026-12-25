"""The answer cache: a repeated question is answered from the store, and never across a difference in access."""
import json
import time
from datetime import date

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

import api  # noqa: E402
from adapters import answer_cache  # noqa: E402
from access_policy import DocACL  # noqa: E402
from adapters.answer_cache import AnswerCache, CachedChat  # noqa: E402
from audit import AuditLog  # noqa: E402
from tests.test_api import SECRET, env  # noqa: E402, F401

A, B = "a" * 32, "b" * 32


class Store(dict):
    down = None                     # "get" or "set": that call fails

    def get(self, key):
        self.reads = getattr(self, "reads", 0) + 1
        if self.down == "get":
            raise ConnectionError("secret-host down")
        return super().get(key)

    def set(self, key, value, ex=None):
        if self.down == "set":
            raise ConnectionError("secret-host down")
        self.ex = ex
        self[key] = value


@pytest.fixture
def cached(env, tmp_path):  # noqa: F811
    """The API with a cache, one public document that every answer cites, and `ask(user, text, ...)` -> (status, events)."""
    store = Store()
    env.registry.register(A, DocACL(), "handbook.pdf", "mgr", 10)
    env.registry.set_status(A, "done", chunks=3)
    env.rag.source_doc_id, env.rag.tokens = A, ("25 days ", "of leave [1].")
    app = api.create_app(env.rag, env.store, SECRET, upload_dir=str(tmp_path / "up3"), audit=AuditLog(env.audit_path),
                         answer_cache=AnswerCache(store, env.registry.encryptor))
    client, logins = TestClient(app), {}

    def ask(user, text="How much leave?", history=(), **options):
        body = {"messages": [*history, {"role": "user", "content": text}], **options}
        if user not in logins:                      # checking a password is slow on purpose: once per user is enough
            logins[user] = env.login(user)
        r = client.post("/v1/chat/completions", json=body, headers=logins[user])
        lines = [ln[6:] for ln in r.text.splitlines() if ln.startswith("data: {")]
        return r.status_code, [json.loads(ln) for ln in lines]
    env.store_, env.ask, env.client_ = store, ask, client
    return env


def saved(reply):
    return any(e["type"] == "saved" for e in reply[1])


def text(reply):
    return "".join(e["choices"][0]["delta"]["content"] for e in reply[1] if e["type"] == "token")


def test_a_repeated_question_is_answered_without_searching_or_the_model(cached):
    first, again = cached.ask("staff"), cached.ask("staff", "  how much   LEAVE? ")
    assert not saved(first) and saved(again) and len(cached.rag.queries) == 1
    assert text(first) == text(again) == "25 days of leave [1]."
    kept = [[e for e in r[1] if e["type"] in ("sources", "outcome")] for r in (first, again)]
    assert kept[0] == kept[1]
    rows = [json.loads(ln) for ln in open(cached.audit_path, encoding="utf-8")]
    assert [r.get("saved_answer") for r in rows if r["event"] == "chat"] == [None, True]        # who asked is still on record


def test_the_store_holds_nothing_readable_and_the_answer_expires(cached):
    cached.ask("staff")
    blob = repr(dict(cached.store_)).lower()
    assert len(cached.store_) == 1 and cached.store_.ex == 24 * 3600
    assert not any(word in blob for word in ("leave", "handbook", "staff", A))


def test_people_with_different_access_never_share_an_answer(cached):
    cached.ask("mgr")
    assert not saved(cached.ask("staff")) and not saved(cached.ask("root"))


@pytest.mark.parametrize("change", ["upload", "finish", "delete"])
def test_any_change_to_the_visible_documents_makes_the_answer_unreachable(cached, change):
    if change == "finish":
        cached.registry.register(B, DocACL(), "new.pdf", "mgr", 1)
    cached.ask("staff")
    assert saved(cached.ask("staff"))
    if change == "upload":
        cached.registry.register(B, DocACL(), "new.pdf", "mgr", 1)
    elif change == "finish":
        cached.registry.set_status(B, "done", chunks=1)
    else:
        r = cached.client_.delete(f"/v1/documents/{A}", headers=cached.login("root"))
        assert r.status_code == 200
    assert not saved(cached.ask("staff"))


def test_a_document_the_person_cannot_see_does_not_disturb_their_saved_answers(cached):
    cached.ask("staff")
    cached.registry.register(B, DocACL(min_rank=99), "board.pdf", "root", 1)
    assert saved(cached.ask("staff"))


@pytest.mark.parametrize("options", [{"doc_ids": [A]}, {"text": "How much sick leave?"}])
def test_another_file_or_question_is_another_answer(cached, options):
    cached.ask("staff")
    assert not saved(cached.ask("staff", **options))


def test_the_mode_the_date_the_settings_and_a_named_reader_are_part_of_the_key(cached, monkeypatch):
    cache = AnswerCache(Store(), cached.registry.encryptor)
    chat, deep = (CachedChat(None, cache, cached.registry, None, mode=m) for m in ("normal", "deep"))
    staff, other = (api.User(id=n, rank=1, groups=("HR",)) for n in ("staff", "other"))

    def key(user=staff, day=1):
        return chat._situation("q", user, None, date(2026, 1, day))[0]
    before = key()
    assert before != deep._situation("q", staff, None, date(2026, 1, 1))[0]
    assert before == key(other) and before != key(day=2)                    # the same access is the same key, whoever asks
    monkeypatch.setenv("GENERATOR_MODEL", "another-model")
    assert key() != before
    monkeypatch.undo()
    cached.registry.register(B, DocACL(min_rank=99, users=("staff", "other")), "for-two.pdf", "root", 1)
    assert key() != key(other)


def test_a_conversation_is_never_answered_from_the_cache(cached):
    cached.ask("staff")
    history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    assert not saved(cached.ask("staff", history=history)) and len(cached.store_) == 1


def test_only_finished_cited_answers_are_saved(cached):
    for tokens, fail in ((("I don't know based on the documents available to you.",), None), (("No citation.",), None), (("25 days [1]", "."), "mid")):
        cached.rag.tokens, cached.rag.fail = tokens, fail
        cached.ask("staff")
        assert not cached.store_
    cached.rag.fail, cached.rag.source_doc_id = None, B                     # a source the registry does not know
    cached.rag.tokens = ("25 days [1].",)
    cached.ask("staff")
    assert not cached.store_


def test_an_answer_overtaken_by_a_change_is_not_saved(cached):
    original = cached.rag.stream_answer

    async def slow(*args, **kwargs):
        async for tok in original(*args, **kwargs):
            yield tok
        cached.registry.register(B, DocACL(), "new.pdf", "mgr", 1)          # uploaded while the model was writing
    cached.rag.stream_answer = slow
    assert text(cached.ask("staff")) and not cached.store_


def test_fresh_writes_a_new_answer_and_replaces_the_saved_one(cached):
    cached.ask("staff")
    cached.rag.tokens = ("30 days [1].",)
    assert text(cached.ask("staff", fresh=True)) == "30 days [1]."
    assert saved(again := cached.ask("staff")) and text(again) == "30 days [1]."


def test_an_altered_or_moved_entry_is_never_shown(cached):
    cached.ask("staff")
    key, value = next(iter(cached.store_.items()))
    cached.ask("staff", "Another question")
    other = next(k for k in cached.store_ if k != key)
    cached.store_[other] = value                                            # a valid answer under another question's key
    assert not saved(cached.ask("staff", "Another question"))


@pytest.mark.parametrize("broken", ["get", "set"])
def test_when_the_cache_fails_questions_are_still_answered_and_the_outage_is_on_record(cached, monkeypatch, broken):
    now = [1000.0]
    monkeypatch.setattr(answer_cache, "_clock", lambda: now[0])
    cached.store_.down = broken
    for _ in range(3):
        status, events = reply = cached.ask("staff")
        assert status == 200 and text(reply) == "25 days of leave [1]." and not saved(reply)
    assert cached.store_.reads == 1                                         # a dead cache is not asked again for every question
    log = open(cached.audit_path, encoding="utf-8").read()
    assert log.count("answer_cache_unavailable") == 1 and "secret-host" not in log
    cached.store_.down = None
    now[0] += answer_cache.RETRY_AFTER_S + 1                                # it is tried again, and works
    cached.ask("staff")
    assert saved(cached.ask("staff"))


def test_a_cache_that_hangs_is_given_up_on(cached, monkeypatch):
    monkeypatch.setattr(answer_cache, "GIVE_UP_S", 0.2)
    monkeypatch.setattr(cached.store_, "get", lambda key: time.sleep(3), raising=False)
    started = time.perf_counter()
    assert text(cached.ask("staff")) == text(cached.ask("staff")) == "25 days of leave [1]."
    assert time.perf_counter() - started < 2.5
    assert open(cached.audit_path, encoding="utf-8").read().count("answer_cache_unavailable") == 1


def test_without_a_cache_nothing_changes(cached):
    env_client = cached.client
    for _ in range(2):
        r = env_client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "x"}], "fresh": True}, headers=cached.login("staff"))
        assert r.status_code == 200 and '"saved"' not in r.text
