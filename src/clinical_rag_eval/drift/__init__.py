"""Drift monitoring for judge-score time-series.

Pattern lifted from healthcare-cost-ops/services/forecast/monitor.py.
Same PSI + 2-sample KS approach; the target is now the per-question
judge-score time-series (one row per (judge, case_id, run_ts, score))
instead of forecast residuals. Severity bands:

  ok     PSI <= 0.10
  watch  0.10 < PSI <= 0.25  OR  KS p < 0.05
  alert  PSI > 0.25          OR  KS p < 0.01
"""
from clinical_rag_eval.drift.psi_ks import (
    compute_psi,
    ks_two_sample,
    evaluate_judge_drift,
    DriftFinding,
)

__all__ = ["compute_psi", "ks_two_sample", "evaluate_judge_drift", "DriftFinding"]
