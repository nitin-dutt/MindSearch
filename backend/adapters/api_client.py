"""MindSearch as tools for another assistant (alignment_plan AGENT-03): the functions an MCP server offers.

This is a CLIENT of the HTTP API, not a second way into the databases: it logs in as one MindSearch user, so the assistant sees exactly
what that user may see, and every call is audit-logged by the API like any other.

    MINDSEARCH_URL (default http://localhost:8000), MINDSEARCH_USER, MINDSEARCH_PASSWORD
"""
import json
import os

import requests


class MindSearchError(RuntimeError):
    """The call did not work. The message is safe to show; it never contains the password or the token."""


class MindSearchClient:
    def __init__(self, url, username, password, session=None, timeout=120):
        self.url, self._login, self.session, self.timeout = url.rstrip("/"), (username, password), session or requests.Session(), timeout
        self._token = None

    @classmethod
    def from_env(cls):
        missing = [k for k in ("MINDSEARCH_USER", "MINDSEARCH_PASSWORD") if not os.getenv(k)]
        if missing:
            raise MindSearchError(f"Set {' and '.join(missing)} to the account the assistant should search as.")
        return cls(os.getenv("MINDSEARCH_URL", "http://localhost:8000"), os.environ["MINDSEARCH_USER"], os.environ["MINDSEARCH_PASSWORD"])

    def _send(self, method, path, **kwargs):
        try:
            return self.session.request(method, self.url + path, timeout=self.timeout, **kwargs)
        except requests.RequestException as e:
            raise MindSearchError(f"MindSearch is not reachable ({type(e).__name__}).") from None

    def _call(self, method, path, **kwargs):
        for attempt in (1, 2):
            if self._token is None:
                r = self._send("POST", "/v1/auth/login", json={"username": self._login[0], "password": self._login[1]})
                if r.status_code != 200:
                    raise MindSearchError(f"MindSearch refused the login (HTTP {r.status_code}).")
                self._token = r.json()["access_token"]
            r = self._send(method, path, headers={"Authorization": f"Bearer {self._token}"}, **kwargs)
            if r.status_code == 401 and attempt == 1:       # the token expired: log in once more
                self._token = None
                continue
            break
        if r.status_code == 404:
            raise MindSearchError("Not found (or this account may not see it).")
        if r.status_code != 200:
            raise MindSearchError(f"MindSearch answered HTTP {r.status_code}.")
        return r

    def ask(self, question: str, deep: bool = False) -> dict:
        """{"answer", "outcome", "sources"}: the answer with the passages it cites. `deep` uses the agent loop (slower)."""
        body = {"messages": [{"role": "user", "content": question}], "deep": deep}
        r = self._call("POST", "/v1/chat/completions", json=body)
        text, outcome, sources, done = [], None, [], False
        for line in r.content.decode("utf-8").split("\n"):
            if not line.startswith("data: "):
                continue
            if line[6:].strip() == "[DONE]":
                done = True
                break
            event = json.loads(line[6:])
            if event["type"] == "token":
                text.append(event["choices"][0]["delta"]["content"])
            elif event["type"] == "outcome":
                outcome = event["outcome"]
            elif event["type"] == "sources":
                sources = [s for s in event["sources"] if s.get("cited")]
            elif event["type"] == "error":
                raise MindSearchError(event["message"])
        if not done:
            raise MindSearchError("The answer was cut off.")
        return {"answer": "".join(text), "outcome": outcome, "sources": sources}

    def list_documents(self) -> list:
        """The documents this account may read."""
        return self._call("GET", "/v1/documents").json()["documents"]

    def read_passages(self, doc_id: str, start: int = 0, limit: int = 5) -> dict:
        """The text of a document as it was indexed, a few passages at a time."""
        if len(doc_id) != 32 or not set(doc_id) <= set("0123456789abcdef"):      # it goes into the URL: nothing but an id may
            raise MindSearchError("That is not a document id.")
        return self._call("GET", f"/v1/documents/{doc_id}/passages", params={"start": start, "limit": limit}).json()
