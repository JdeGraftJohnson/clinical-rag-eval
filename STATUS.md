# clinical-rag-eval — STATUS

Living document of what exists, what's stubbed, what's next.

## Done (this session)

- Repo scaffold + `pyproject.toml` + entry-point `clinical-rag-eval` + MIT license
- `types.py` — pydantic data contracts (`EvalCase`, `RagAnswer`, `RagCitation`, `RetrievedChunk`, `JudgeFinding`, `JudgeSeverity`)
- **3 deterministic judges**:
  - `citation_coverage` — every `expected_citations` DOI must appear in `RagAnswer.citations`
  - `refusal_consistency` — refusal-expected ↔ refusal-emitted invariant
  - `must_mention` — every `must_mention` term must appear in the answer body
- **1 LLM-as-judge**: `faithfulness` — Claude judges groundedness / over-claim / citation-trust with prompt caching of the retrieved-evidence block
- **1 paired auditor**: `citation_audit` — confirms / dismisses / escalates each deterministic citation finding (scalable-oversight pattern)
- `orchestrator.py` — fans out judges, fires auditors, merges severities, renders `audit_report.md` + `audit_record.json` + `judge_scores.jsonl`
- `drift/psi_ks.py` — PSI + 2-sample KS + severity bands on judge-score time-series
- `tracking/ledger.py` — JSONL run ledger with optional MLflow + LangSmith mirrors
- `retrieval/embed.py` — `HybridRetriever` skeleton (PyTorch BGE-large dense + BM25 sparse)
- `configs/eval_suite_v1.yml` — 6 cases (5 answerable + 1 refusal)
- `examples/sample_run/` — committed end-to-end run output (clean, no critical findings)
- `tests/test_smoke.py` — **10/10 passing** with no optional extras installed

## Next, in priority order

### Judges
- [ ] `judges/deterministic/doi_resolves.py` — Crossref round-trip on every cited DOI
- [ ] `judges/deterministic/pii_scrubber.py` — zero-PHI invariant
- [ ] `judges/deterministic/format_compliance.py` — answer-section structure rules
- [ ] `judges/llm/relevance.py` — answer-relevance grader
- [ ] `judges/llm/clinical_safety.py` — contraindication / dosage / red-flag grader
- [ ] `judges/llm/evidence_quality.py` — GRADE-style strength rating grader
- [ ] `judges/auditors/refusal_audit.py` — paired auditor for `refusal_consistency`
- [ ] `judges/auditors/safety_audit.py` — paired auditor for `clinical_safety`

### Retrieval & Generation
- [ ] `corpus/ingest.py` — PubMed E-utils + Crossref + Semantic Scholar Graph API → Chroma index
- [ ] `corpus/sample_manifest.json` — 50 public PubMed IDs covering the eval cases
- [ ] `retrieval/hybrid.py` — split out the Cohere rerank path
- [ ] `retrieval/graph_walk.py` — MeSH knowledge-graph fallback
- [ ] `generation/answer.py` — cite-or-refuse Claude prompt with version pin
- [ ] `generation/refusal_gate.py` — evidence-thin detector before generation

### MCP & Tracking
- [ ] `mcp/server.py` — FastMCP exposing `list_questions`, `run_eval`, `get_report`
- [ ] `tracking/inspect_emit.py` — write `inspect_ai`-compatible JSON for `inspect_petri eval`

### Drift
- [ ] `drift/cli.py` — `clinical-rag-eval drift --baseline ... --current ...` subcommand
- [ ] Wire orchestrator to append to a baseline `judge_scores.jsonl` and compute drift on every run

### Docs
- [ ] `docs/ARCHITECTURE.md`
- [ ] `docs/JUDGE_CATALOG.md` — each judge + its scalable-oversight justification
- [ ] `docs/MCP_USAGE.md`
- [ ] `docs/LANGSMITH_INTEGRATION.md`
- [ ] `docs/LIMITATIONS.md` — names the LoRA fine-tuning path explicitly without scope-creep

## Blockers (require operator decision)

1. **Q&A authoring source** — the 6 cases in `eval_suite_v1.yml` are placeholders with publicly-known DOIs. If the operator's OneDrive Q&A pairs become available, replace `expected_citations` / `must_mention` / `safety_red_flags` with the operator-authored content per `johndegraft-app/docs/project-treatment-plan.md` §1.
2. **Anthropic key budget** — full 6-case run with 4 LLM judges + 3 auditors ≈ 25 LLM calls per run; at Sonnet 4.6 rates ≈ $0.40/run with prompt caching. Confirm acceptable cron budget.
3. **Corpus location** — sample manifest currently points to public PubMed IDs only. Decide whether the larger biomedical corpus (if the operator has one staged) lives in this repo's `corpus/` or in a private fork that mounts at runtime.
