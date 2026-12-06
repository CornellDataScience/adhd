"""Inference-time harness around Mamba-3 decoding.

Fights greedy collapse (phrase echo / signature loops) without changing weights.
Does not teach comprehension — that still needs better SFT / RAG.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


DEFAULT_TEMPLATE = (
    "Continue the following naturally. Do not repeat the prompt.\n\n"
    "{prompt}"
)


@dataclass(frozen=True)
class HarnessConfig:
    top_k: int = 40
    top_p: float = 0.9
    temperature: float = 0.8
    repetition_penalty: float = 1.15
    max_retries: int = 2
    wrap_template: bool = True
    # Cut when a span of this many words repeats immediately.
    loop_ngram: int = 8


def wrap_prompt(prompt: str, *, enabled: bool = True, template: str = DEFAULT_TEMPLATE) -> str:
    prompt = prompt.rstrip()
    if not enabled:
        return prompt
    if "{prompt}" not in template:
        raise ValueError("template must contain '{prompt}'")
    return template.format(prompt=prompt)


def truncate_loops(text: str, ngram: int = 8) -> str:
    """Cut at the first immediate repeat of a word span or of the first line."""
    if not text:
        return text
    # Exact line echoes (common with signature / prompt restart).
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 2 and lines[0] == lines[1]:
        return lines[0]
    if ngram < 2:
        return text
    words = text.split()
    if len(words) < 4:
        return text
    # Prefer longer spans first so a full phrase is cut, not a short fragment.
    # Floor at ``ngram`` only as a hint; scan up to half the sequence.
    max_n = min(64, len(words) // 2)
    min_n = min(ngram, max_n)
    for n in range(max_n, min_n - 1, -1):
        for i in range(n, len(words) - n + 1):
            if words[i - n : i] == words[i : i + n]:
                return " ".join(words[:i]).rstrip()
    return text


def looks_collapsed(text: str, prompt: str = "") -> bool:
    """Heuristic: output is mostly a repeated prompt fragment or a short looping phrase."""
    cleaned = text.strip()
    if not cleaned:
        return True
    prompt_line = prompt.strip().splitlines()[0].strip() if prompt.strip() else ""
    if prompt_line and cleaned.count(prompt_line) >= 2:
        return True
    # Same 6+ word span appearing 3+ times.
    words = cleaned.split()
    if len(words) >= 18:
        span = " ".join(words[:6])
        if cleaned.count(span) >= 3:
            return True
    # Extremely low unique-token ratio on longer strings.
    tokens = re.findall(r"\S+", cleaned.lower())
    if len(tokens) >= 24:
        unique = len(set(tokens))
        if unique / len(tokens) < 0.25:
            return True
    return False


def postprocess(text: str, prompt: str = "", *, ngram: int = 8) -> str:
    text = truncate_loops(text, ngram=ngram)
    # Drop a leading echo of the last prompt line when the model restarts it.
    if prompt:
        last = prompt.strip().splitlines()[-1].strip()
        if last and text.lstrip().startswith(last):
            text = text.lstrip()[len(last) :].lstrip("\n")
    return text.strip()
