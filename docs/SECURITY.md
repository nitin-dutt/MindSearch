# Security

What is protected, how, and the known limits. Back to the [README](../README.md).

## Security Model and Limits

**What is protected**
- **Identity:** callers log in and receive a signed token (HS256 JWT); the role is never taken from a client header. Failed logins are rate limited and every login, upload, denial and chat is written to an audit log (queries stored as a hash, not text).
- **Access control:** one rule (clearance level + departments + super roles, from `org_policy.yaml`) is compiled into both the Qdrant filter and the Neo4j filter, and every hop of a graph traversal is checked. Exhaustive tests confirm both stores return exactly what the rule allows.
- **Encryption at rest:** chunk text is AES-GCM-256 encrypted with a key supplied through the environment (never generated or stored next to the data). Each ciphertext is bound to its record and access rule, so editing the database to widen access, or copying restricted ciphertext onto a public record, makes decryption fail.
- **Uploads:** filenames are never used as paths; type, size and file signature are checked; the plaintext upload is deleted after ingestion.
- **Answer cache:** saved answers in the local Redis are AES-GCM-256 encrypted and found through a keyed hash of the question plus the reader's level, groups and exact set of visible documents, so people with different access never share one, and a deleted document's answers cannot be found again (they expire within 24 hours).
- **Exposure:** Redis, Neo4j and vLLM are bound to localhost; secrets live in `.env`.

**What is NOT protected (stated plainly)**
- Entity names, relationship names and the entity-to-passage links in Neo4j are stored in plaintext (each link carries the document's access rule and is checked on every graph step) (protected by access filters and Neo4j login, not encryption). Embeddings are not encrypted. The keyword index stores, per chunk, keyed hashes of its distinct words (the key is derived from the data key, so a stolen database cannot be matched against a word list), but it still reveals how many distinct terms a chunk has and which chunks share terms.
- There is no TLS in this repository: put a reverse proxy with HTTPS in front before exposing it beyond a trusted network.
- A super role sees everything; its activity is audited, not blocked.
- Hostile text inside a document the user is allowed to read can still mislead the model (prompt injection through permitted content).
- The login rate limiter and audit log are per-process and local; production needs a shared store and an append-only log destination. `/metrics` is unauthenticated (counters only).

It is accurate to say access to documents is enforced in the database queries and chunk text is encrypted at rest. It is not accurate to say exfiltration is impossible or that everything is encrypted.

## Security & Encryption Latency

Produced by `python backend/benchmark_security.py` (2000 iterations after warm-up, single thread, AES-GCM-256):

| Chunk size | Encrypt p50 | Decrypt p50 | Throughput (p50) |
| :--- | :---: | :---: | :---: |
| 300 chars | 0.0009 ms | 0.0009 ms | ~1.1 M chunks/s |
| 600 chars | 0.0010 ms | 0.0010 ms | ~1.0 M chunks/s |
| 1200 chars | 0.0013 ms | 0.0011 ms | ~0.8-0.9 M chunks/s |

Hardware: AMD Ryzen 9 8940HX, Python 3.11.7, Windows 11. Encryption cost is negligible next to embedding, reranking and LLM generation.
