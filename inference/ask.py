"""Ask path: repo-filtered retrieve, RAG prompt, then generate when a model is loaded.

``retrieve()`` with ``repos=None`` reads the whole chunks table. On the full
corpus (~220k rows) that times out, so this path always passes a repo list.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable

from inference.retrieve_hygiene import pool_size, sanitize_results

DEMO_REPOS = [
    "CornellDataScience/adhd",
    "CornellDataScience/adaptive-cache",
    "CornellDataScience/geometry-dash-rl",
    "CornellDataScience/EuclidRL",
    "CornellDataScience/slurm-aware",
    "CornellDataScience/FTM-Snake",
    "CornellDataScience/PneumoniaDetection",
    "CornellDataScience/Genomics",
]

# Reranker yes-prob. Off-topic questions often return scores ~0; do not generate then.
MIN_RERANK_SCORE = float(os.environ.get("ASK_MIN_SCORE", "0.15"))

# paper-moderation (~131k chunks) and computecluster (~31k) are indexed, but
# retrieve() still pulls every matching row into the process. Keep the demo
# on this smaller set unless ASK_REPOS or the request names something else.


def load_project_env(path: Path | None = None) -> None:
    """Load KEY=VALUE lines from the repo ``.env`` without overriding the process."""
    env_path = path or Path(__file__).resolve().parent.parent / ".env"
    if not env_path.is_file():
        return
    for line in env_path.read_text().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        if key and key not in os.environ:
            os.environ[key] = value.strip().strip('"').strip("'")


def resolve_repos(repos: list[str] | None = None) -> list[str]:
    """Repo filter for ``retrieve()``. Never returns an empty list.

    Omitted ``repos`` uses ``ASK_REPOS`` (comma-separated) or ``DEMO_REPOS``.
    """
    if repos is None:
        raw = os.environ.get("ASK_REPOS", "").strip()
        if raw:
            chosen = [part.strip() for part in raw.split(",") if part.strip()]
        else:
            chosen = list(DEMO_REPOS)
    else:
        chosen = [repo.strip() for repo in repos if repo and repo.strip()]
    if not chosen:
        raise ValueError(
            "repos must name at least one repository. "
            "retrieve() with no repo filter loads the full chunks table and times out."
        )
    return chosen


def public_error(exc: BaseException) -> str:
    """Exception text safe to return to a client. Strips the database URL."""
    detail = getattr(exc, "detail", None)
    text = detail if isinstance(detail, str) else str(exc)
    secret = os.environ.get("DATABASE_URL", "")
    if secret:
        text = text.replace(secret, "DATABASE_URL")
    return text[:400]


def run_ask(
    question: str,
    *,
    k: int = 3,
    repos: list[str] | None = None,
    retrieve_fn: Callable[..., dict] | None = None,
    generate_fn: Callable[..., dict] | None = None,
    collapse_gate: bool = True,
) -> dict[str, Any]:
    """Retrieve with a repo filter, then generate from that context when possible.

    ``generate_fn`` receives ``(question, results, timing_ms)`` and returns the
    generate-response fields (``answer``, ``model``, latency, token counts).
    When it is omitted, the response is retrieval-only and still includes sources.

    ``collapse_gate`` (default True) replaces stuttery / off-topic LM text with a
    sources-only message. Set False to keep the raw generation while still
    marking ``generation_status`` as ``collapsed``.
    """
    question = question.strip()
    if not question:
        raise ValueError("question must not be empty")
    repos = resolve_repos(repos)
    if retrieve_fn is None:
        retrieve_fn = _retrieve

    fetch_k = pool_size(k)
    retrieved = retrieve_fn(question, k=fetch_k, repos=repos)
    raw_results = list(retrieved.get("results") or [])
    results = sanitize_results(question, raw_results, k)
    timing = dict(retrieved.get("timing_ms") or {"embed": 0, "search": 0, "rerank": 0})
    sources = _sources(results)
    payload: dict[str, Any] = {
        "repos": repos,
        "sources": sources,
        "retrieval_timing_ms": timing,
        "model": None,
        "generation_latency_ms": None,
        "output_tokens": None,
        "tokens_per_second": None,
        "detail": None,
    }
    if not results:
        payload["answer"] = (
            "Nothing in the demo repositories matched that question. "
            "Try a question about one of the indexed projects."
        )
        payload["generation_status"] = "no_results"
        return payload
    top_score = max(float(item.get("score") or 0) for item in results)
    if top_score < MIN_RERANK_SCORE:
        payload["answer"] = (
            "I do not know from the indexed repository context. "
            "Try a more specific question about one of the demo projects."
        )
        payload["generation_status"] = "no_results"
        payload["detail"] = f"top_score={top_score:.4f} below MIN_RERANK_SCORE={MIN_RERANK_SCORE}"
        return payload
    if generate_fn is None:
        payload["answer"] = _retrieval_only_answer(len(sources))
        payload["generation_status"] = "model_not_ready"
        return payload
    try:
        generated = generate_fn(question, results, timing)
    except Exception as exc:
        status = getattr(exc, "status_code", None)
        if status == 503:
            payload["answer"] = _retrieval_only_answer(len(sources))
            payload["generation_status"] = "model_not_ready"
            return payload
        payload["answer"] = _retrieval_only_answer(len(sources))
        payload["generation_status"] = "generation_error"
        payload["detail"] = public_error(exc)
        return payload

    answer = str(generated.get("answer") or "")
    payload["model"] = generated.get("model")
    payload["generation_latency_ms"] = generated.get("generation_latency_ms")
    payload["output_tokens"] = generated.get("output_tokens")
    payload["tokens_per_second"] = generated.get("tokens_per_second")

    if _answer_collapsed(answer, question):
        payload["raw_answer"] = answer
        payload["generation_status"] = "collapsed"
        if collapse_gate:
            payload["answer"] = _collapsed_answer(len(sources))
            payload["detail"] = "generator output looked collapsed; returning sources only"
        else:
            payload["answer"] = answer
            payload["detail"] = "collapse gate off; showing raw generator output"
        return payload

    payload["answer"] = answer
    payload["generation_status"] = "generated"
    return payload


def _retrieve(question: str, k: int = 4, repos: list[str] | None = None, **kwargs):
    import importlib

    module = importlib.import_module("retrieval.retrieve")
    return module.retrieve(question, k=k, repos=repos, **kwargs)


def _answer_collapsed(answer: str, question: str) -> bool:
    from inference.decode_harness import looks_collapsed

    cleaned = answer.strip()
    if not cleaned:
        return True
    if looks_collapsed(cleaned, question):
        return True
    words = cleaned.split()
    if len(words) < 4 and "do not know" not in cleaned.lower():
        return True
    # CPT often invents long off-topic prose with no citation markers.
    lower = cleaned.lower()
    if len(words) >= 40 and "[" not in cleaned and "do not know" not in lower:
        return True
    # Immediate phrase stutter not caught by the default n-gram cut.
    if " of the " in lower and lower.count(" of the ") >= 4:
        return True
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    if lines:
        from collections import Counter

        if Counter(lines).most_common(1)[0][1] >= 3:
            return True
    return False


def _collapsed_answer(count: int) -> str:
    noun = "source" if count == 1 else "sources"
    return (
        f"The generator did not produce a reliable answer. "
        f"See the {count} retrieved {noun} below."
    )


def _retrieval_only_answer(count: int) -> str:
    noun = "chunk" if count == 1 else "chunks"
    return (
        f"Found {count} matching {noun} in the demo repositories. "
        "The answer model is not loaded, so this reply is the retrieved sources."
    )


def _sources(results: list[dict]) -> list[dict]:
    from inference.rag_prompt import extract_sources

    sources = extract_sources(results)
    for source, result in zip(sources, results):
        source["score"] = float(result["score"])
        source["excerpt"] = _excerpt(result["chunk"]["text"])
    return sources


def _excerpt(text: str, limit: int = 280) -> str:
    flat = " ".join(text.split())
    if len(flat) <= limit:
        return flat
    return flat[: limit - 1].rstrip() + "…"
