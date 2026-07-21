"""PSI + 2-sample KS for judge-score drift."""
from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

LOG = logging.getLogger("clinical_rag_eval.drift")


@dataclass
class DriftFinding:
    judge: str
    n_ref: int
    n_cur: int
    psi: float | None
    ks_stat: float | None
    ks_pvalue: float | None
    mean_ref: float | None
    mean_cur: float | None
    severity: str       # 'ok' | 'watch' | 'alert'
    status: str = "measured"  # measured | missing_current | new_current | insufficient_samples


def compute_psi(ref: np.ndarray, cur: np.ndarray, *, bins: int = 10) -> float:
    if len(ref) == 0 or len(cur) == 0:
        return 0.0
    edges = np.quantile(ref, np.linspace(0, 1, bins + 1))
    edges[0] = -np.inf
    edges[-1] = np.inf
    edges = np.unique(edges)
    if len(edges) < 3:
        return 0.0
    ref_h, _ = np.histogram(ref, bins=edges)
    cur_h, _ = np.histogram(cur, bins=edges)
    ref_p = ref_h / max(ref_h.sum(), 1)
    cur_p = cur_h / max(cur_h.sum(), 1)
    eps = 1e-6
    ref_p = np.where(ref_p == 0, eps, ref_p)
    cur_p = np.where(cur_p == 0, eps, cur_p)
    return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))


def ks_two_sample(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    if len(a) == 0 or len(b) == 0:
        return 0.0, 1.0
    a_s = np.sort(a)
    b_s = np.sort(b)
    allv = np.concatenate([a_s, b_s])
    cdf_a = np.searchsorted(a_s, allv, side="right") / len(a_s)
    cdf_b = np.searchsorted(b_s, allv, side="right") / len(b_s)
    d = float(np.max(np.abs(cdf_a - cdf_b)))
    n_e = len(a) * len(b) / (len(a) + len(b))
    lam = (math.sqrt(n_e) + 0.12 + 0.11 / math.sqrt(n_e)) * d
    p = 2.0 * sum((-1) ** (j - 1) * math.exp(-2.0 * (lam ** 2) * (j ** 2)) for j in range(1, 101))
    return d, float(min(max(p, 0.0), 1.0))


def _severity(psi: float, ks_p: float) -> str:
    if psi > 0.25 or ks_p < 0.01:
        return "alert"
    if psi > 0.10 or ks_p < 0.05:
        return "watch"
    return "ok"


def evaluate_judge_drift(
    *, ref_scores: pd.DataFrame, cur_scores: pd.DataFrame
) -> list[DriftFinding]:
    """Both frames must have columns: judge, score (float)."""
    findings: list[DriftFinding] = []
    ref_by = ref_scores.groupby("judge", sort=False)
    cur_by = cur_scores.groupby("judge", sort=False)
    ref_judges = set(ref_by.groups.keys())
    cur_judges = set(cur_by.groups.keys())
    for judge in sorted(ref_judges | cur_judges):
        ref = (
            ref_by.get_group(judge)["score"].dropna().values
            if judge in ref_judges else np.array([], dtype=float)
        )
        cur = (
            cur_by.get_group(judge)["score"].dropna().values
            if judge in cur_judges else np.array([], dtype=float)
        )
        mean_ref = float(np.mean(ref)) if len(ref) else None
        mean_cur = float(np.mean(cur)) if len(cur) else None
        if judge not in cur_judges:
            findings.append(DriftFinding(
                judge=judge, n_ref=len(ref), n_cur=0,
                psi=None, ks_stat=None, ks_pvalue=None,
                mean_ref=mean_ref, mean_cur=None,
                severity="alert", status="missing_current",
            ))
            continue
        if judge not in ref_judges:
            findings.append(DriftFinding(
                judge=judge, n_ref=0, n_cur=len(cur),
                psi=None, ks_stat=None, ks_pvalue=None,
                mean_ref=None, mean_cur=mean_cur,
                severity="watch", status="new_current",
            ))
            continue
        if len(ref) < 5 or len(cur) < 5:
            findings.append(DriftFinding(
                judge=judge, n_ref=len(ref), n_cur=len(cur),
                psi=None, ks_stat=None, ks_pvalue=None,
                mean_ref=mean_ref, mean_cur=mean_cur,
                severity="watch", status="insufficient_samples",
            ))
            continue
        psi = compute_psi(ref, cur)
        ks_s, ks_p = ks_two_sample(ref, cur)
        findings.append(DriftFinding(
            judge=judge, n_ref=len(ref), n_cur=len(cur),
            psi=psi, ks_stat=ks_s, ks_pvalue=ks_p,
            mean_ref=mean_ref, mean_cur=mean_cur,
            severity=_severity(psi, ks_p),
        ))
    return findings


def write_report(findings: list[DriftFinding], path: str | Path) -> dict:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "n_judges": len(findings),
        "reference_judges": sorted(f.judge for f in findings if f.status != "new_current"),
        "current_judges": sorted(f.judge for f in findings if f.status != "missing_current"),
        "missing_judges": sorted(f.judge for f in findings if f.status == "missing_current"),
        "new_judges": sorted(f.judge for f in findings if f.status == "new_current"),
        "insufficient_sample_judges": sorted(
            f.judge for f in findings if f.status == "insufficient_samples"
        ),
        "by_severity": {
            "alert": sum(1 for f in findings if f.severity == "alert"),
            "watch": sum(1 for f in findings if f.severity == "watch"),
            "ok":    sum(1 for f in findings if f.severity == "ok"),
        },
        "findings": [asdict(f) for f in findings],
    }
    p.write_text(json.dumps(summary, indent=2, default=str))
    LOG.info("drift report written: %s  alert=%d watch=%d",
             p, summary["by_severity"]["alert"], summary["by_severity"]["watch"])
    return summary
