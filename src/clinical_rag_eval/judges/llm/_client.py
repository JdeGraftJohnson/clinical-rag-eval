"""Anthropic SDK helper with prompt caching for the retrieved-evidence block."""
from __future__ import annotations

import logging
import os
from typing import Any

LOG = logging.getLogger("clinical_rag_eval.llm")

_DEFAULT_MODEL = "claude-sonnet-4-6"
_FALLBACK_MODEL = "claude-haiku-4-5-20251001"


def get_client():
    try:
        from anthropic import Anthropic
    except ImportError as e:
        raise RuntimeError(
            "anthropic SDK not installed. `pip install clinical-rag-eval[llm]`"
        ) from e
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY not set in environment")
    return Anthropic()


def grade(
    *,
    system: str,
    user_text: str,
    cached_context: str | None = None,
    model: str | None = None,
    max_tokens: int = 1024,
) -> dict[str, Any]:
    """Issue one graded call. Caches the retrieved-evidence block for re-use
    across judges that inspect the same answer (faithfulness, safety, etc.).
    """
    client = get_client()
    model = model or os.environ.get("CLINICAL_RAG_EVAL_MODEL", _DEFAULT_MODEL)
    content: list[dict[str, Any]] = []
    if cached_context:
        content.append({
            "type": "text", "text": cached_context,
            "cache_control": {"type": "ephemeral"},
        })
    content.append({"type": "text", "text": user_text})
    try:
        resp = client.messages.create(
            model=model, max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": content}],
        )
    except Exception as e:
        LOG.warning("primary model %s failed (%s) — retrying %s", model, e, _FALLBACK_MODEL)
        resp = client.messages.create(
            model=_FALLBACK_MODEL, max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": content}],
        )
    text = "".join(b.text for b in resp.content if b.type == "text")
    usage = getattr(resp, "usage", None)
    return {
        "text": text,
        "model": resp.model,
        "input_tokens": getattr(usage, "input_tokens", None),
        "output_tokens": getattr(usage, "output_tokens", None),
        "cache_read_input_tokens": getattr(usage, "cache_read_input_tokens", None),
        "cache_creation_input_tokens": getattr(usage, "cache_creation_input_tokens", None),
    }
