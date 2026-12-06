"""Post-retrieve ranking cleanup for the ask path.

Reranker scores often saturate near 1.0. Demote schema/example noise, prefer
code/readme chunks, and boost hits whose path or symbol overlaps the question.
"""

from __future__ import annotations

import re
from typing import Any

PREFERRED_KINDS = frozenset({"code", "readme", "doc"})
NOISE_PATH_SUFFIXES = (
    ".schema.json",
    "/examples.json",
    "/STATUS.md",
    "/RESULTS.md",
    "/FINETUNE.md",
    "/pyproject.toml",
    "/package.json",
    "/setup.cfg",
    "/uv.lock",
    "/Cargo.toml",
)
TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")


def sanitize_results(
    question: str,
    results: list[dict[str, Any]],
    k: int,
) -> list[dict[str, Any]]:
    """Re-score and keep the best ``k`` results with consecutive ranks from 1."""
    if k < 1:
        raise ValueError("k must be at least 1")
    if not results:
        return []

    q_tokens = {tok.lower() for tok in TOKEN_RE.findall(question)}
    scored: list[tuple[float, int, dict[str, Any]]] = []
    for index, result in enumerate(results):
        chunk = result["chunk"]
        base = float(result.get("score") or 0)
        adj = base + _bonus(question, q_tokens, chunk) - _penalty(chunk)
        scored.append((adj, index, result))

    scored.sort(key=lambda item: (-item[0], item[1]))
    cleaned = []
    for rank, (_adj, _index, result) in enumerate(scored[:k], start=1):
        item = {
            "rank": rank,
            "score": float(result.get("score") or 0),
            "chunk": result["chunk"],
        }
        cleaned.append(item)
    return cleaned


def pool_size(k: int, *, max_pool: int = 20) -> int:
    """How many candidates to request from retrieve before hygiene."""
    return min(max(k * 3, k + 6), max_pool)


def _bonus(question: str, q_tokens: set[str], chunk: dict) -> float:
    bonus = 0.0
    kind = (chunk.get("kind") or "").lower()
    if kind in PREFERRED_KINDS:
        bonus += 0.12
    path = chunk.get("path") or ""
    path_l = path.lower()
    symbol = (chunk.get("symbol") or "").lower()
    if symbol and symbol in question.lower():
        bonus += 0.35
    for part in re.split(r"[/_.\-\s]+", path_l):
        if len(part) >= 3 and part in q_tokens:
            bonus += 0.08
    # Function-style identifiers in the question matching the path basename.
    base = path_l.rsplit("/", 1)[-1]
    stem = base.rsplit(".", 1)[0]
    if stem and stem in q_tokens:
        bonus += 0.15
    return bonus


def _penalty(chunk: dict) -> float:
    path = (chunk.get("path") or "").replace("\\", "/")
    path_l = path.lower()
    penalty = 0.0
    for suffix in NOISE_PATH_SUFFIXES:
        if path_l.endswith(suffix.lower()) or path_l.endswith(suffix.lower().lstrip("/")):
            penalty += 0.55
            break
    if "/contracts/" in f"/{path_l}" and path_l.endswith(".json"):
        penalty += 0.25
    kind = (chunk.get("kind") or "").lower()
    if kind and kind not in PREFERRED_KINDS:
        penalty += 0.05
    return penalty
