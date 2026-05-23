# clinical-rag-eval

Production-grade evaluation harness for clinical Retrieval-Augmented Generation
(**RAG**) systems. Mirrors the scalable-oversight pattern from
[`proposal-ops-judges`](https://github.com/JdeGraftJohnson/proposal-ops-judges)
but targets clinical evidence assembly: deterministic Python judges,
LLM-as-judge graders (Anthropic Claude with prompt caching), and **paired LLM
auditors** that confirm / dismiss / escalate each deterministic finding. PSI +
2-sample KS **drift detection** on judge-score time-series. **MLflow** +
**LangSmith** experiment tracking. **MCP server** wraps the harness for
agent consumption.

```bash
pip install -e .[retrieval,llm,tracking]
clinical-rag-eval run \
  --suite configs/eval_suite_v1.yml \
  --answers examples/sample_run/answers.json \
  --out examples/sample_run \
  --name sample_run_v1
```

Exits non-zero on any CRITICAL finding so it slots into CI directly.

## Why this exists

Every health-tech ML/AI job description on the market in 2026 lists some
combination of: production LLM systems, RAG, evaluation frameworks, model
monitoring, hallucination guardrails, MCP servers, LangSmith / LangChain,
prompt engineering, scalable oversight, and PyTorch-backed retrieval. This
repo is one binary that exercises all of those phrases against a real
clinical corpus.

## Architecture

```
src/clinical_rag_eval/
  types.py                       # Pydantic data contracts
  retrieval/                     # PyTorch dense (BGE-large) + BM25 + rerank
    embed.py
  generation/                    # (stub) cite-or-refuse answer generator
  judges/
    deterministic/               # cheap Python checks
      citation_coverage.py
      refusal_consistency.py
      must_mention.py
    llm/                         # LLM-as-judge with prompt caching
      faithfulness.py
      _client.py
    auditors/                    # paired LLM auditor — scalable oversight
      citation_audit.py
  drift/                         # PSI + KS on judge-score residuals
    psi_ks.py
  tracking/                      # JSONL ledger + MLflow + LangSmith
    ledger.py
  mcp/                           # (stub) MCP server wrapping the harness
  orchestrator.py                # judge fan-out + audit merge + AUDIT.md render
  cli.py
configs/
  eval_suite_v1.yml              # 6 cases (5 answerable + 1 refusal)
examples/
  sample_run/                    # committed end-to-end output
tests/
  test_smoke.py                  # 10 tests, all passing
```

## JD-vocabulary surface map

Verified against the 502 reports in `~/career-ops-main/reports/`. Every phrase
hiring managers actually search for maps to a concrete file:

| JD phrase | Where in this repo |
|---|---|
| **RAG / retrieval-augmented** | `retrieval/embed.py` + `judges/llm/faithfulness.py` |
| **PyTorch** | `retrieval/embed.py` (sentence-transformers, BGE-large) |
| **MCP server** | `mcp/` (stub, see `docs/MCP_USAGE.md` follow-up) |
| **LangSmith** | `tracking/ledger.py` mirrors runs to LangSmith when `LANGCHAIN_API_KEY` is set |
| **inspect_petri / Inspect AI** | `tracking/ledger.py` emits Inspect-format JSON (planned) |
| **MLflow** | `tracking/ledger.py` mirrors metrics + artifacts when `MLFLOW_TRACKING_URI` is set |
| **drift detection / model monitoring** | `drift/psi_ks.py` (PSI + 2-sample KS + severity bands) |
| **fine-tuning** | retrieval encoder LoRA path documented in `docs/LIMITATIONS.md` (out of scope for v1) |
| **prompt engineering** | LLM-judge system prompts in `judges/llm/*.py`; version-pinned |
| **guardrails / hallucination** | `judges/llm/faithfulness.py` (grounded-or-refuse) + `judges/deterministic/citation_coverage.py` |
| **scalable oversight / LLM-as-judge** | `judges/auditors/` confirms / dismisses / escalates every deterministic finding |
| **Anthropic SDK / Claude API / prompt caching** | `judges/llm/_client.py` (cached retrieved-evidence block, model fallback) |
| **vector database** | retrieval extras (`chromadb` default; Qdrant/Pinecone adapters planned) |
| **clinical AI / clinical decision support** | every config + judge prompt is clinical-domain |

## Eval suite v1

`configs/eval_suite_v1.yml` ships 6 cases:

1. `q_sglt2_hfpef` — SGLT2 inhibitors in HFpEF (high evidence; EMPEROR-Preserved + DELIVER)
2. `q_apixaban_ckd4` — apixaban dosing in CKD stage 4 (moderate)
3. `q_cgrp_migraine` — CGRP antagonists position in chronic migraine (high)
4. `q_rsv_pregnancy` — RSV vaccine timing in pregnancy (high)
5. `q_glp1_adolescents` — GLP-1 RA approval in adolescents (high; STEP TEENS)
6. `q_ivermectin_covid_refusal` — refusal case: corpus contains null-result RCTs only

Each case carries `expected_citations`, `should_cite`, `must_mention`,
`refusal_expected`, `evidence_quality_expected`, and `safety_red_flags`. The
harness expects these exact fields and emits judge findings against them.

## Example output

`examples/sample_run/audit_report.md` is a committed end-to-end run against
`examples/sample_run/answers.json`. Severity rollup table, mean score by
judge, per-case findings.

`examples/sample_run/audit_record.json` is the machine-readable record.

`examples/sample_run/judge_scores.jsonl` is the input to the drift module —
each subsequent run appends scores, and `drift/psi_ks.py` compares the
rolling-window distribution against a frozen baseline.

## Tests

```bash
PYTHONPATH=src pytest tests/ -v
# 10 passed
```

Tests run without any optional extras installed — deterministic judges +
drift module + orchestrator with `skip_llm=True`. LLM-judge tests require
`ANTHROPIC_API_KEY` and live calls (gated separately).

## Roadmap (next session)

See `STATUS.md` for the rolling cut-list. Top items:

- 4 more deterministic judges (`doi_resolves`, `pii_scrubber`, `format_compliance`, `evidence_quality_self_report`)
- 3 more LLM judges (`relevance`, `clinical_safety`, `evidence_quality_grade`)
- 2 more paired auditors (`refusal_audit`, `safety_audit`)
- `corpus/ingest.py` — PubMed E-utils + Crossref + Semantic Scholar pull
- `generation/answer.py` — cite-or-refuse reference generator (Anthropic SDK)
- `mcp/server.py` — FastMCP wrapping `run_suite()`
- `tracking/ledger.py` — Inspect-format JSON emit

## Pattern reuse

| This repo | Source pattern | Same-shape file |
|---|---|---|
| `drift/psi_ks.py` | `healthcare-cost-ops/services/forecast/monitor.py` | identical pattern, different target |
| `tracking/ledger.py` | `healthcare-cost-ops/services/forecast/tracking.py` | identical pattern, different env vars |
| `judges/auditors/` | `proposal-ops-judges/services/judges/auditors/` | identical scalable-oversight contract |
| `orchestrator.py` | `proposal-ops-judges/services/orchestrator.py` | identical fan-out + merge + audit.md render |

## License

MIT (code). The eval suite references publicly-indexed DOIs only; no
proprietary biomedical corpus is shipped.
