"""Run every judge against every (case, answer) pair, fire paired auditors,
merge severities, write AUDIT.md + audit_record.json.
"""
from __future__ import annotations

import json
import logging
import time
from collections import Counter
from pathlib import Path
from typing import Iterable

import yaml

from clinical_rag_eval.judges.deterministic import ALL as DETERMINISTIC
from clinical_rag_eval.judges.llm import ALL as LLM_JUDGES
from clinical_rag_eval.judges.auditors import ALL as AUDITORS
from clinical_rag_eval.tracking import track as track_run
from clinical_rag_eval.types import EvalCase, JudgeFinding, JudgeSeverity, RagAnswer

LOG = logging.getLogger("clinical_rag_eval.orchestrator")


def load_suite(path: str | Path) -> list[EvalCase]:
    raw = yaml.safe_load(Path(path).read_text())
    return [EvalCase(**c) for c in raw["cases"]]


def load_answers(path: str | Path) -> dict[str, RagAnswer]:
    raw = json.loads(Path(path).read_text())
    return {a["question_id"]: RagAnswer(**a) for a in raw["answers"]}


def run_suite(
    *,
    cases: list[EvalCase],
    answers: dict[str, RagAnswer],
    skip_llm: bool = False,
    out_dir: str | Path = "examples/sample_run",
    run_name: str = "clinical_rag_eval",
) -> dict:
    started = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    all_findings: list[JudgeFinding] = []

    for case in cases:
        ans = answers.get(case.id)
        if ans is None:
            all_findings.append(JudgeFinding(
                judge="orchestrator", case_id=case.id,
                severity=JudgeSeverity.CRITICAL, score=0.0,
                message="no answer produced for case",
            ))
            continue
        case_findings: list[JudgeFinding] = []
        for jf in DETERMINISTIC:
            case_findings.extend(jf(case=case, answer=ans))
        if not skip_llm:
            for jf in LLM_JUDGES:
                case_findings.extend(jf(case=case, answer=ans))
            for af in AUDITORS:
                audited = af(case=case, answer=ans, findings=case_findings)
                pairs_with = getattr(af, "pairs_with", None)
                if pairs_with:
                    case_findings = [f for f in case_findings if f.judge != pairs_with] + audited
        all_findings.extend(case_findings)

    record = {
        "run_name": run_name,
        "started_at": started,
        "ended_at": time.time(),
        "n_cases": len(cases),
        "n_findings": len(all_findings),
        "findings": [f.model_dump(mode="json") for f in all_findings],
        "summary": _summarize(all_findings),
    }
    rec_path = out / "audit_record.json"
    rec_path.write_text(json.dumps(record, indent=2, default=str))
    md_path = out / "audit_report.md"
    md_path.write_text(_render_md(record, cases))
    scores_path = out / "judge_scores.jsonl"
    with scores_path.open("w") as f:
        for fnd in all_findings:
            f.write(json.dumps({
                "judge": fnd.judge, "case_id": fnd.case_id,
                "severity": fnd.severity.value, "score": fnd.score,
            }) + "\n")
    LOG.info("audit written -> %s  (n_findings=%d)", md_path, len(all_findings))

    flat_metrics: dict[str, float] = {}
    for sev, count in record["summary"]["by_severity"].items():
        flat_metrics[f"count_{sev}"] = float(count)
    for judge, mean in record["summary"]["mean_score_by_judge"].items():
        if mean is not None:
            flat_metrics[f"mean_score__{judge}"] = float(mean)
    track_run(
        name=run_name,
        params={"n_cases": len(cases), "skip_llm": skip_llm,
                "deterministic_judges": [getattr(j, "name", j.__name__) for j in DETERMINISTIC],
                "llm_judges": [] if skip_llm else [getattr(j, "name", j.__name__) for j in LLM_JUDGES],
                "auditors": [] if skip_llm else [getattr(j, "name", j.__name__) for j in AUDITORS]},
        metrics=flat_metrics,
        artifacts={"audit_report": str(md_path),
                   "audit_record": str(rec_path),
                   "judge_scores": str(scores_path)},
        started_at=started,
    )
    return record


def _summarize(findings: Iterable[JudgeFinding]) -> dict:
    findings = list(findings)
    by_sev = Counter(f.severity.value for f in findings)
    by_judge_scores: dict[str, list[float]] = {}
    for f in findings:
        if f.score is not None:
            by_judge_scores.setdefault(f.judge, []).append(f.score)
    return {
        "by_severity": {sev: by_sev.get(sev, 0) for sev in ("pass", "suggestion", "important", "critical")},
        "mean_score_by_judge": {j: (sum(xs) / len(xs)) for j, xs in by_judge_scores.items()},
    }


_BANNERS = {"critical": "[CRITICAL]", "important": "[IMPORTANT]",
            "suggestion": "[SUGGESTION]", "pass": "[OK]"}


def _render_md(record: dict, cases: list[EvalCase]) -> str:
    lines = ["# Clinical RAG Eval — Audit Report\n",
             f"- run: `{record['run_name']}`",
             f"- cases: {record['n_cases']}",
             f"- findings: {record['n_findings']}", ""]
    s = record["summary"]["by_severity"]
    lines.append(f"## Severity rollup\n")
    lines.append("| Severity | Count |")
    lines.append("|---|---|")
    for sev in ("critical", "important", "suggestion", "pass"):
        lines.append(f"| {_BANNERS[sev]} | {s.get(sev, 0)} |")
    lines.append("\n## Mean score by judge\n")
    lines.append("| Judge | Mean score |")
    lines.append("|---|---|")
    for j, m in sorted(record["summary"]["mean_score_by_judge"].items()):
        lines.append(f"| `{j}` | {m:.3f} |" if m is not None else f"| `{j}` | n/a |")
    lines.append("\n## Per-case findings\n")
    by_case: dict[str, list[dict]] = {}
    for f in record["findings"]:
        by_case.setdefault(f["case_id"], []).append(f)
    cases_by_id = {c.id: c for c in cases}
    for cid in sorted(by_case):
        case = cases_by_id.get(cid)
        q = case.question if case else "(unknown case)"
        lines.append(f"### `{cid}` — {q}\n")
        for f in by_case[cid]:
            banner = _BANNERS.get(f["severity"], "[?]")
            audit = f" — audited: {f.get('auditor_verdict')}" if f.get("auditor_verdict") else ""
            lines.append(f"- {banner} **{f['judge']}**{audit}: {f['message']}")
        lines.append("")
    return "\n".join(lines)
