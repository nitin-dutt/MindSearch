"""Answer cache: the same question from people with the same access is answered once (alignment_plan CACHE-01).

An adapter around chat.ChatService, with the same `begin(...)`: api.py uses it when ANSWER_CACHE_URL is set. Handbooks and procedures get
the same questions again and again; a saved answer appears at once and costs the model nothing. It does not make answers better.

The danger is showing someone an answer written from documents they may not read, or from a document that is gone. So nothing is ever
"cleared": the access situation is PART OF THE KEY, and is read again from the document registry for every question. The key is a keyed
hash (HMAC) of
    the question (spaces and capitals ignored), the chosen files, deep or normal mode, today's date (the model is told the date),
    every setting and the system prompts,
    the person's level, groups and administrator status, and
    every document this person can see now, with its status, last change and access rule.
Upload, finish, delete or re-class a document, or change the person's level, and the key is a different one: the old answer can no longer
be found, and expires. The person's name is part of the key only when a document they can see is shared with people by name.

What is saved: finished answers that cite at least one source. Never an "I don't know", a failed or interrupted reply, or a reply inside a
conversation (it depends on what was said before). The access situation is checked again after the answer was written: if it changed
meanwhile, or a source is not a registered document this person can see, nothing is saved.

Redis holds only the hashes and AES-GCM ciphertext bound to its key: no question, answer or file name is readable there.

If Redis fails, questions are answered without the cache (the user's decision, 2026-12-23: a cache only saves time, so losing it must not
stop the chat). It is not silent: every outage is logged, audited and counted (mindsearch_answer_cache_total{result="unavailable"}). After
a failure Redis is left alone for RETRY_AFTER_S seconds, so a dead cache does not add its timeout to every question.
"""
import datetime
import hashlib
import hmac
import json
import logging
import time

import anyio

import conversation as conv
import metrics
from audit import text_fingerprint
from chat import ANSWERED, ChatTurn
from llm import PROMPTS
from settings import get_settings

log = logging.getLogger("mindsearch.security")
FORMAT = 1                      # raise it when the saved form or the pipeline changes in a way the settings do not show
PREFIX = "mindsearch:answer:"
TIMEOUT_S = 0.5                 # a local Redis answers in about a millisecond
GIVE_UP_S = 1.0                 # for the whole call: looking up the name of a stopped container took 8 s, which TIMEOUT_S does not cover
RETRY_AFTER_S = 30.0
_clock = time.monotonic          # a name of its own, so a test can move it without stopping every clock in the program


class CacheUnavailable(Exception):
    """Redis failed just now, or failed less than RETRY_AFTER_S ago (`skipped`). The question is answered without it."""

    def __init__(self, reason, skipped=False):
        super().__init__(f"the answer cache is unavailable ({reason})")
        self.reason, self.skipped = reason, skipped


class AnswerCache:
    """Encrypted answers in a key-value store. `store` needs `get(key)` and `set(key, value, ex=seconds)`: redis.Redis, or a fake."""

    def __init__(self, store, encryptor, hours=24):
        self.store, self.encryptor, self.seconds = store, encryptor, int(hours * 3600)
        self._secret = encryptor.subkey("answer-cache")
        self._down_until, self._reason = 0.0, ""

    @classmethod
    def from_settings(cls, encryptor):
        """The configured cache, or None when ANSWER_CACHE_URL is empty (off)."""
        cfg = get_settings()
        if not cfg.answer_cache_url:
            return None
        import redis
        return cls(redis.Redis.from_url(cfg.answer_cache_url, socket_timeout=TIMEOUT_S, socket_connect_timeout=TIMEOUT_S), encryptor, cfg.answer_cache_hours)

    def key(self, *parts) -> str:
        return PREFIX + hmac.new(self._secret, json.dumps([FORMAT, *parts], sort_keys=True).encode(), hashlib.sha256).hexdigest()

    def _call(self, run, *args, **kwargs):
        """One Redis call. Raises CacheUnavailable, and after a failure does not try again for RETRY_AFTER_S."""
        if _clock() < self._down_until:
            raise CacheUnavailable(self._reason, skipped=True)
        try:
            return run(*args, **kwargs)
        except Exception as e:  # noqa: BLE001 - whatever the client raises
            raise self._failed(type(e).__name__) from e

    def _failed(self, reason) -> CacheUnavailable:
        """Leave Redis alone for a while. Only the first of several calls that fail together counts: an abandoned call that fails later
        must not make the pause longer."""
        known = _clock() < self._down_until
        if not known:
            self._down_until, self._reason = _clock() + RETRY_AFTER_S, reason
            log.error("the answer cache failed (%s): answering without it, next try in %.0f s", reason, RETRY_AFTER_S)
        return CacheUnavailable(reason, skipped=known)

    async def in_time(self, run, *args):
        """`load` or `save` in a worker thread, given up after GIVE_UP_S (the thread is left to end on its own)."""
        try:
            with anyio.fail_after(GIVE_UP_S):
                return await anyio.to_thread.run_sync(run, *args, abandon_on_cancel=True)
        except TimeoutError:
            raise self._failed("TimeoutError") from None

    def load(self, key):
        """The saved reply, or None. Raises CacheUnavailable."""
        raw = self._call(self.store.get, key)
        if raw is None:
            return None
        try:
            return json.loads(self.encryptor.decrypt(raw, key.encode()))
        except Exception:  # noqa: BLE001 - altered, copied to another key, or another data key: never shown, answered afresh
            log.error("SECURITY: a saved answer failed its integrity check and was not used (possible tampering)")
            metrics.DECRYPT_FAILURES.inc()
            return None

    def save(self, key, reply: dict):
        self._call(self.store.set, key, self.encryptor.encrypt(json.dumps(reply), key.encode()), ex=self.seconds)


class CachedChat:
    """A ChatService that looks for a saved answer first."""

    def __init__(self, chats, cache: AnswerCache, registry, audit, mode="normal"):
        self.chats, self.cache, self.registry, self.audit, self.mode = chats, cache, registry, audit, mode

    def _situation(self, question, user, doc_ids, today):
        """(cache key, ids of the documents this user can see now). Reads the registry, so it runs in a worker thread."""
        visible = self.registry.access_state(user)
        by_name = any(d["users"] for d in visible)
        who = [user.rank, sorted(user.groups), user.is_super, user.id if by_name else None]
        key = self.cache.key(" ".join(question.split()).casefold(), sorted(set(doc_ids or [])), self.mode, today.isoformat(),
                             get_settings().describe(), PROMPTS, who, visible)
        return key, {d["doc_id"] for d in visible}

    async def begin(self, history, question, user, doc_ids=None, today=None, fresh=False) -> ChatTurn:
        """Like ChatService.begin. `fresh` skips the saved answer and replaces it."""
        if conv.trim_history(history):
            return await self.chats.begin(history, question, user, doc_ids, today)
        today = today or datetime.date.today()
        key, _ = await anyio.to_thread.run_sync(self._situation, question, user, doc_ids, today)
        saved, lookup = None, "fresh" if fresh else "miss"
        if not fresh:
            try:
                saved = await self.cache.in_time(self.cache.load, key)
            except CacheUnavailable as e:               # carry on without it, on record
                lookup = "unavailable"
                self._report(e, user)
        if saved:
            metrics.ANSWER_CACHE.labels("hit").inc()
            metrics.chat_outcome("answered")
            self.audit.log("chat", user=user.id, super_role=user.is_super, query=text_fingerprint(question), saved_answer=True,
                           scoped_docs=len(doc_ids or []))
            return ChatTurn(question, question, False, [], None, 0.0, _replay(saved), ANSWERED)
        metrics.ANSWER_CACHE.labels(lookup).inc()
        turn = await self.chats.begin(history, question, user, doc_ids, today)
        return ChatTurn(turn.question, turn.query, turn.rewritten, turn.searches, turn.result, turn.retrieval_ms,
                        self._watch(turn.events(), key, (question, user, doc_ids, today)), turn.outcome)

    def _report(self, error, user):
        if not error.skipped:                           # once per outage check, not once per question
            self.audit.log("answer_cache_unavailable", user=user.id, reason=error.reason)

    async def _watch(self, events, key, asked):
        """Pass the reply through, and save it once it is complete. A client that disconnects ends this early: nothing is saved."""
        seen = []
        async for event in events:
            seen.append(event)
            yield event
        sources = next((e["sources"] for e in seen if e["type"] == "sources"), [])
        if (any(e["type"] == "error" for e in seen) or not any(e.get("outcome") == ANSWERED for e in seen)
                or not any(s.get("cited") for s in sources)):
            return
        try:
            now, visible = await anyio.to_thread.run_sync(self._situation, *asked)
            if now != key or not {s["doc_id"] for s in sources} <= visible:
                metrics.ANSWER_CACHE.labels("not_saved").inc()
                return
            text = "".join(e["text"] for e in seen if e["type"] == "token")
            reply = {"saved_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                     "before": [e for e in seen if e["type"] in ("standalone", "searches")], "text": text, "sources": sources}
            await self.cache.in_time(self.cache.save, key, reply)
            metrics.ANSWER_CACHE.labels("saved").inc()
        except CacheUnavailable as e:
            metrics.ANSWER_CACHE.labels("save_failed").inc()
            self._report(e, asked[1])
        except Exception as e:  # noqa: BLE001 - the reply is already on the user's screen, so this cannot become an HTTP error
            log.error("an answer could not be saved in the answer cache (%s)", type(e).__name__)
            metrics.ANSWER_CACHE.labels("save_failed").inc()
            self.audit.log("answer_cache_save_failed", user=asked[1].id, reason=type(e).__name__)


async def _replay(saved):
    yield {"type": "saved", "saved_at": saved["saved_at"]}          # the client says that this answer was written earlier
    for event in saved["before"]:
        yield event
    yield {"type": "outcome", "outcome": ANSWERED}
    yield {"type": "token", "text": saved["text"]}
    yield {"type": "sources", "sources": saved["sources"]}
