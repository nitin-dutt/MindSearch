# Roadmap

What is planned next, and what of the original roadmap is done. Back to the [README](../README.md).

## Future Roadmap & Next Steps

Planned next steps (items marked *done in v2* have already shipped):

### Phase 1: Ingestion Optimization & OCR Fallback
- **Neo4j `UNWIND` Batch Ingestion (done in v2):** Transition from single-transaction Cypher insertions to parameterized batch `UNWIND` queries to accelerate Knowledge Graph construction by **10x–50x**.
- **OCR for scanned pages and pictures (built and measured):** image-only PDF pages, pictures inside Word files and uploaded images are read with local Tesseract before chunking, with confidence reporting and size limits. Measured: answer in the indexed text 0% before, 79.6% after, about 1 s per page; dotted-line junk is removed by shape. The chat answers from scans and cites them as 'page N (scanned)'. Remaining: a page-level signal for pages that are mostly noise.
- **Entity lookup (done in v2):** `CONTAINS` string scans were replaced by exact, indexed entity keys.

### Phase 2: Enterprise Identity & Granular Multi-Tenant RBAC
- **Done in v2:** token-based login, organization-configurable access policy applied to both vector and graph retrieval, upload hardening, audit log, rate limiting. **Remaining:**
- **Identity Provider Integration:** Connect to on-premises **Keycloak / Active Directory / LDAP** for SSO authentication.
- **Admin Security Console:** Deploy a Next.js/React management console allowing administrators to multiselect security clearance tags (`[Level 1, HR, Legal, Exec]`) on upload.

### Phase 3: Multimodal RAG (Charts, Tables & Diagrams)
- **Visual Element Extraction:** Use PyMuPDF to extract embedded charts, diagrams, and figures during ingestion.
- **VLM Semantic Captioning:** Route images to lightweight local Vision-Language Models (e.g., `moondream2` or `LLaVA` via Ollama) to generate searchable text summaries stored in Qdrant.
- **Inline Visual Rendering:** Pass image source identifiers back to the chat UI to display original diagrams alongside text answers.

### Phase 4: CI/CD Quality Gates & Evaluation Pipelines
- **CI (done in v2):** GitHub Actions runs lint, the full test suite against real Neo4j and Qdrant (88% coverage, floor 80%), a Docker build and a dependency audit on every push, which flags pinned packages with known vulnerabilities. **Remaining:**
- **Automated RAGAS Regression Tests:** Integrate evaluation runs into CI/CD pipelines to block releases if Answer Relevancy or Faithfulness degrades below established thresholds.
- **Dedicated Judge LLMs (partly done in v2: the judge is a separate model run in a separate pass):** Decouple evaluation onto specialized grading models (e.g., `Prometheus-2` or `Patronus`) to prevent judge workloads from contending for serving VRAM.

### Phase 5: Distributed Tracing & APM
- **OpenTelemetry Instrumentation:** Instrument all critical stages (PyMuPDF, Qdrant lookup, Neo4j traversal, Cross-Encoder scoring, vLLM inference) with OpenTelemetry spans.
- **Jaeger / Grafana Telemetry:** Export distributed traces to inspect millisecond breakdowns for every single user request.
