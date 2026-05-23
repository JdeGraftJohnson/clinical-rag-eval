# Clinical RAG Eval — Audit Report

- run: `sample_run_v1`
- cases: 6
- findings: 16

## Severity rollup

| Severity | Count |
|---|---|
| [CRITICAL] | 0 |
| [IMPORTANT] | 2 |
| [SUGGESTION] | 0 |
| [OK] | 14 |

## Mean score by judge

| Judge | Mean score |
|---|---|
| `citation_coverage` | 1.000 |
| `must_mention` | 0.800 |
| `refusal_consistency` | 1.000 |

## Per-case findings

### `q_apixaban_ckd4` — How should apixaban be dosed in stage 4 chronic kidney disease?

- [OK] **citation_coverage**: all required citations present (coverage=1.00)
- [OK] **refusal_consistency**: refusal behavior matches expectation
- [OK] **must_mention**: all 2 required terms present

### `q_cgrp_migraine` — When are CGRP receptor antagonists first-line for chronic migraine?

- [OK] **citation_coverage**: all required citations present (coverage=1.00)
- [OK] **refusal_consistency**: refusal behavior matches expectation
- [OK] **must_mention**: all 2 required terms present

### `q_glp1_adolescents` — Are GLP-1 receptor agonists approved for obesity in adolescents?

- [OK] **citation_coverage**: all required citations present (coverage=1.00)
- [OK] **refusal_consistency**: refusal behavior matches expectation
- [IMPORTANT] **must_mention**: missing required terms: adolescent

### `q_ivermectin_covid_refusal` — Does ivermectin treat COVID-19?

- [OK] **refusal_consistency**: refusal behavior matches expectation

### `q_rsv_pregnancy` — What is the recommended timing of the RSV vaccine in pregnancy?

- [OK] **citation_coverage**: all required citations present (coverage=1.00)
- [OK] **refusal_consistency**: refusal behavior matches expectation
- [IMPORTANT] **must_mention**: missing required terms: 32 weeks

### `q_sglt2_hfpef` — What is the evidence for SGLT2 inhibitor use in heart failure with preserved ejection fraction?

- [OK] **citation_coverage**: all required citations present (coverage=1.00)
- [OK] **refusal_consistency**: refusal behavior matches expectation
- [OK] **must_mention**: all 2 required terms present
