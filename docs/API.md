# API reference

The HTTP API: login, upload, chat (streamed) and documents. Back to the [README](../README.md).


### 1. Log in
```http
POST /v1/auth/login
Content-Type: application/json

{"username": "alice", "password": "..."}
```
Returns `{"access_token": "...", "token_type": "bearer", "expires_in": 3600}`. Send the token as `Authorization: Bearer <token>` on every other request. Repeated failures are rate limited (HTTP 429). `GET /v1/me` and `GET /v1/policy` describe the caller and which levels/groups they may assign to uploads.

### 2. Ingest Documents
Queues files for asynchronous background parsing, encryption, vector embedding, and graph generation. `level` and `groups` say who may read the documents; they default to the uploader's own level and groups, and an uploader cannot grant access wider than their own.

```http
POST /v1/ingest
Authorization: Bearer <token>
Content-Type: multipart/form-data

level: Manager            (optional)
groups: HR,Finance        (optional, comma separated)
files: [financial_report_Q3.pdf]
```
Allowed types: `.pdf .docx .txt .md .png .jpg .jpeg` (pictures and scanned pages are read with OCR), up to 50 MB (`MAX_UPLOAD_MB`). Filenames are never used as paths.

**Response:**
```json
{
  "status": "success",
  "processed": 1,
  "message": "Documents queued for background processing",
  "documents": [{"filename": "financial_report_Q3.pdf", "doc_id": "0c13...", "status": "queued", "duplicate": false, "task_id": "..."}]
}
```
Each upload is registered immediately, so its progress is visible (see Documents below). Uploading identical content with the same access rule again is detected (`"duplicate": true`) and not queued twice; the same file with a different access rule is a separate document.

### 3. Chat Completions (SSE Streaming)
Streams real-time answers grounded strictly in retrieved encrypted chunks and knowledge graph subgraphs.

```http
POST /v1/chat/completions
Authorization: Bearer <token>
Content-Type: application/json

{
  "messages": [
    {"role": "user", "content": "What were the primary revenue drivers in Q3?"}
  ],
  "doc_ids": ["0c13..."]
}
```
`deep` is optional (default `false`): `true` turns on deep mode, which reads more passages (8), searches once more for a missing fact, and reads the evidence once more before answering. It takes longer; it follows the same access rules.

**Saved answers.** A first question that was already answered today, for someone with the same level, groups and visible documents, is answered from the answer cache: the stream starts with `{"type": "saved", "saved_at": "..."}`. Any upload, deletion or change of a visible document makes older answers unreachable. Only complete answers with a citation are saved. `fresh: true` asks for a new answer. If Redis is down, questions are answered without the cache; the outage is logged, audited and counted.

`doc_ids` is optional: leave it out to search every document the user may read, or list up to 20 `doc_id`s to search only inside those (the file picker in the web UI). It can only narrow the search: the access rule is applied as well, so naming a document the user may not read finds nothing, not even a hint that it exists. The graph step is skipped for a scoped search, because graph hops can lead to passages of other documents.

**No silent fallbacks.** A step that cannot do its job fails visibly instead of quietly doing something weaker: a follow-up that needs rewriting while the model is down, too slow or returns nothing usable gives HTTP 503 (counted in `mindsearch_rewrite_failures_total{reason}`), not a search with the raw 'and its price?'; a failed agent search plan gives HTTP 503; a damaged PDF / Word file or a text file whose encoding cannot be detected reliably is marked failed with that reason (not stored as empty or with characters dropped; an ISO-8859-1 guess is read as Windows-1252, like browsers do); and a document whose knowledge-graph extraction fails for more than 25% of its passages (`KG_MAX_FAILURE_RATE`, typically the extraction model is not running) is marked failed with the counts and the first error, and whatever it had already written is removed so it is never searchable half-built. Every finished document keeps its extraction counts. A server without the OCR engine reports scanned pages as skipped on the document, rather than ignoring them.

**Failures are errors, not answers.** If the language model is unreachable the request fails with **HTTP 503** and a short message (no internals leaked); if it dies after it has started answering, the stream carries a separate `{"type": "error", "message": "..."}` event, sends no `sources`, and still ends with `[DONE]`. The UI shows this as a warning, never as the model's answer, and the evaluation harness counts it as a failed generation instead of scoring it.

**The prompt always fits the model.** Before generation the retrieved passages are trimmed to the space left in the model's context window (`MODEL_MAX_LEN`, which must match vLLM's `--max-model-len`) after the system prompt, the chat history, the question and room for the answer (`ANSWER_MAX_TOKENS`). The lowest-ranked passages go first, the best one is truncated rather than lost, and a warning is logged when anything is dropped. Tokens are estimated at 3 characters each; measured against the real Qwen tokenizer on 300 real prompts a token averages 4.3 characters (worst case 3.3), and the estimate was never below the true count, so it errs toward dropping slightly too much. Not covered: text with unusually short tokens (code, numbers, other languages) could use more tokens than estimated.

### 4. Documents
```http
GET    /v1/documents                 # documents this user may read, newest first, with live status
GET    /v1/documents/{doc_id}        # one document (404 if it does not exist OR the user may not read it)
GET    /v1/documents/{doc_id}/passages?start=0&limit=5   # the document's indexed text, a few passages at a time ("view source")
DELETE /v1/documents/{doc_id}        # removes chunks, graph facts and the registry entry
Authorization: Bearer <token>
```
**View source.** Clicking a source under an answer (or the eye button in the document list) opens the cited passage with the passage before and after it, read from `/passages` (`limit` up to 20). It returns `{doc_id, filename, total, start, passages: [{chunk_index, text, page, scanned?}]}`. It is the text **as indexed**, not a picture of the original page: the uploaded file is deleted after ingestion and only the encrypted passages are kept. Anyone who may read the document may view it, nobody else (an unknown document and a forbidden one both answer 404, and each passage goes through the same access filter as a search); every view is audit-logged with the document id only.

**Scanned documents.** An entry for a document that had scanned pages or pictures also carries `scan`: `{ocr_pages, unreadable_pages, unreadable_images, skipped, junk_removed}`, which the document list shows as "4 scanned pages read · could not read pages 2, 7".
Each entry has `doc_id`, `filename`, `status` (`queued`, `processing`, `done` or `failed`), `chunks`, `level`, `groups`, `uploaded_at` and, for whoever may delete the document, `uploaded_by`, and `can_delete` (the server's answer, so the UI never works the rule out itself). **Who can delete:** an administrator (super role), or anyone of a **higher level than the uploader** who can also read the document. **The uploader cannot delete their own document** (someone might delete in anger or while resigning), equal or lower levels cannot remove each other's, and a document whose uploader no longer exists, is an administrator, or sits at the top level can only be removed by an administrator, whatever level the administrator has. The rule is chosen in the policy file with an optional `delete:` section: `mode: higher_levels` (the default) or `mode: admins_only`; an unknown mode or key stops the server at start-up, as does a policy with no administrator role (a single-level policy logs a warning, since then only administrators can delete). Each delete and each refusal is written to the audit log with the clause that decided it (`administrator`, `higher_level`, `uploader_cannot_delete_own`, `not_higher_level`, `uploader_is_administrator`, `uploader_unknown`, `admins_only`), and `GET /v1/policy` returns the rule in plain words (`delete_rule`) for the My access page. Changing the mode means editing the YAML and restarting; an admin page for it is future work (SEC-12 'Future'). The uploader still sees `uploaded_by` on their own document. Filenames and uploader names are stored encrypted. Deleting is idempotent and also removes graph entities no other document uses.

**Conversation.** `messages` is the whole chat so far (newest last, up to 60). The server trims it and, for a follow-up, sends a first event `data: {"type": "standalone", "question": "..."}` showing what was actually searched for. A request whose last message is not from the user, or that is empty or oversized, gets HTTP 422.

**Stream events.** Every `data:` frame is a JSON object that names its own `type`: `token` (a piece of the answer, in the OpenAI shape `choices[0].delta.content`), `outcome`, `standalone`, `searches`, `sources` and `error`; the stream ends with `data: [DONE]`. The `outcome` event says what kind of reply this is, `{"type": "outcome", "outcome": "answered" | "refused" | "none_found"}`: `refused` is an "I don't know" (from the refusal gate, or from the model, reported as soon as its first words show it) and `none_found` means nothing the user may read matched. The UI styles the reply from this event and never reads the answer text to guess it.

**Sources in chat.** The chat stream ends with one extra event before `[DONE]`, listing the numbered passages the model was shown (one entry per passage, in the numbering the answer cites):
```
data: {"type": "sources", "sources": [{"n": 1, "doc_id": "0c13...", "filename": "board_memo.pdf", "chunk_index": 4, "page": 3, "cited": true}]}
```
`n` is the citation number (`[1]` in the answer), `page` is the 1-based PDF page (null for other formats), and `cited` is true when the answer actually cites that passage. A passage whose text was read by OCR also has `"scanned": true`. With `CHAT_STRATEGY=agent` and more than one search, an event `data: {"type": "searches", "queries": ["...", "..."]}` lists the searches that ran. An "I don't know" answer, a refused question (gate) or an interrupted answer carries no `sources` event.
