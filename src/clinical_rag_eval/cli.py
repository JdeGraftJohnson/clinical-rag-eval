"""CLI: clinical-rag-eval run --suite ... --answers ...

Wired through pyproject's [project.scripts]. Always callable as a module
(`python -m clinical_rag_eval`) for environments without an installed entry
point.
"""
from __future__ import annotations

import argparse
import logging
import sys

from clinical_rag_eval.orchestrator import load_answers, load_suite, run_suite


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="clinical-rag-eval")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="run an eval suite against pre-computed RAG answers")
    p_run.add_argument("--suite", required=True, help="path to configs/eval_suite_*.yml")
    p_run.add_argument("--answers", required=True, help="path to a JSON file of RagAnswer objects")
    p_run.add_argument("--out", default="examples/sample_run", help="output directory")
    p_run.add_argument("--skip-llm", action="store_true",
                       help="skip LLM-as-judge calls (offline / no ANTHROPIC_API_KEY)")
    p_run.add_argument("--name", default="clinical_rag_eval")
    p_run.add_argument("--verbose", "-v", action="store_true")

    a = p.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if a.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-5s %(name)s %(message)s",
    )

    if a.cmd == "run":
        cases = load_suite(a.suite)
        answers = load_answers(a.answers)
        rec = run_suite(
            cases=cases, answers=answers,
            skip_llm=a.skip_llm, out_dir=a.out, run_name=a.name,
        )
        summary = rec["summary"]["by_severity"]
        critical = summary.get("critical", 0)
        if critical > 0:
            print(f"[FAIL] {critical} critical finding(s) — see {a.out}/audit_report.md")
            return 1
        print(f"[OK] no critical findings — see {a.out}/audit_report.md")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
