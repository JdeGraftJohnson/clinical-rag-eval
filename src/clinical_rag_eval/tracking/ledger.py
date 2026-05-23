"""JSONL run ledger with optional MLflow + LangSmith mirrors.

Pattern lifted from healthcare-cost-ops/services/forecast/tracking.py.
Same shape; same env-var-gated mirroring semantics.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

LOG = logging.getLogger("clinical_rag_eval.tracking")


@dataclass
class RunRecord:
    run_id: str
    name: str
    started_at: float
    ended_at: float
    config_hash: str
    params: dict[str, Any]
    metrics: dict[str, float]
    artifacts: dict[str, str]
    env: dict[str, str] = field(default_factory=dict)
    status: str = "completed"


def _hash(d: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:12]


def _env() -> dict[str, str]:
    out: dict[str, str] = {"python": sys.version.split()[0], "platform": platform.platform()}
    for pkg in ("pandas", "numpy", "pydantic", "anthropic", "sentence_transformers",
                "torch", "chromadb", "mlflow", "langsmith"):
        try:
            mod = __import__(pkg)
            out[pkg] = getattr(mod, "__version__", "unknown")
        except Exception:
            pass
    return out


def track(
    *,
    name: str,
    params: Mapping[str, Any],
    metrics: Mapping[str, float],
    artifacts: Mapping[str, str],
    ledger_path: str | Path = "logs/eval_runs.jsonl",
    started_at: float | None = None,
) -> RunRecord:
    started = started_at or time.time()
    ended = time.time()
    cfg_hash = _hash(dict(params))
    run_id = f"{int(started)}-{cfg_hash}"
    rec = RunRecord(
        run_id=run_id, name=name, started_at=started, ended_at=ended,
        config_hash=cfg_hash, params=dict(params),
        metrics={k: float(v) for k, v in metrics.items() if v is not None},
        artifacts=dict(artifacts), env=_env(),
    )
    lp = Path(ledger_path)
    lp.parent.mkdir(parents=True, exist_ok=True)
    with lp.open("a") as f:
        f.write(json.dumps(asdict(rec), default=str) + "\n")
    LOG.info("eval run logged: %s -> %s", run_id, lp)

    if os.environ.get("MLFLOW_TRACKING_URI"):
        try:
            import mlflow
            mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
            mlflow.set_experiment(os.environ.get("MLFLOW_EXPERIMENT", "clinical-rag-eval"))
            with mlflow.start_run(run_name=name):
                for k, v in rec.params.items(): mlflow.log_param(k, v)
                for k, v in rec.metrics.items(): mlflow.log_metric(k, v)
                for art_name, art_path in rec.artifacts.items():
                    if Path(art_path).exists():
                        mlflow.log_artifact(art_path, artifact_path=art_name)
                mlflow.set_tag("config_hash", cfg_hash)
        except ImportError:
            LOG.info("mlflow not installed; skipping mirror")
        except Exception as e:
            LOG.warning("mlflow mirror failed: %s", e)

    if os.environ.get("LANGCHAIN_API_KEY") or os.environ.get("LANGSMITH_API_KEY"):
        try:
            from langsmith import Client
            client = Client()
            project = os.environ.get("LANGCHAIN_PROJECT", "clinical-rag-eval")
            client.create_run(
                name=name,
                run_type="chain",
                project_name=project,
                inputs=dict(rec.params),
                outputs={"metrics": rec.metrics, "artifacts": rec.artifacts},
                tags=["clinical-rag-eval", f"config_hash:{cfg_hash}"],
            )
        except ImportError:
            LOG.info("langsmith not installed; skipping trace")
        except Exception as e:
            LOG.warning("langsmith trace failed: %s", e)

    return rec
