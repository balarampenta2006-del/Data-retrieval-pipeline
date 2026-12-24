"""Candidate re-ranking: fast offline heuristic reranker + optional Gemini LLM reranker."""
from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .retrieval import Hit

RERANK_MODES: tuple[str, ...] = ("none", "heuristic", "llm")

_WORD = re.compile(r"\w+", re.UNICODE)


def _terms(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if len(w) > 1}


def heuristic_rerank(query: str, hits: list["Hit"]) -> list["Hit"]:
    """Re-score hits using query-term coverage, exact-phrase boost, and original fusion score."""
    if not hits:
        return []
    q_norm = " ".join(_WORD.findall(query.lower()))
    q_terms = _terms(query)
    max_base = max((h.score for h in hits), default=1.0) or 1.0

    for h in hits:
        base_norm = h.score / max_base
        doc_lower = h.chunk.text.lower()
        doc_terms = _terms(h.chunk.text)
        coverage = len(q_terms & doc_terms) / max(len(q_terms), 1)
        phrase_bonus = 0.25 if (len(q_norm) >= 4 and q_norm in " ".join(_WORD.findall(doc_lower))) else 0.0
        # Heading / early-mention bonus
        head_terms = _terms(h.chunk.text[:200])
        head_cov = len(q_terms & head_terms) / max(len(q_terms), 1)
        h.rerank_score = round(0.50 * base_norm + 0.30 * coverage + 0.10 * head_cov + phrase_bonus, 6)
        h.score = h.rerank_score

    return sorted(hits, key=lambda x: x.score, reverse=True)


def llm_rerank(query: str, hits: list["Hit"], client, blend: float = 0.7) -> list["Hit"]:
    """Score top candidates 0-10 using Gemini in a single batch call; falls back to heuristic on error."""
    if not hits or client is None:
        return heuristic_rerank(query, hits)

    passages = "\n\n".join(
        f"[{i}] {h.chunk.text[:500].replace(chr(10), ' ')}"
        for i, h in enumerate(hits)
    )
    prompt = (
        "Score each passage's relevance to the query on a scale from 0 (irrelevant) to 10 (exact answer). "
        "Return ONLY a JSON array of numbers in the same order as the passages, e.g. [8, 2, 9].\n\n"
        f"Query: {query}\n\nPassages:\n{passages}\n\nJSON scores:"
    )
    try:
        raw = client.generate(prompt, temperature=0.0).strip()
        match = re.search(r"\[[\s\d.,]+\]", raw)
        if not match:
            return heuristic_rerank(query, hits)
        scores = json.loads(match.group(0))
        if len(scores) != len(hits):
            return heuristic_rerank(query, hits)

        max_base = max((h.score for h in hits), default=1.0) or 1.0
        for h, s in zip(hits, scores):
            llm_s = max(0.0, min(10.0, float(s))) / 10.0
            base_s = h.score / max_base
            h.rerank_score = round(blend * llm_s + (1.0 - blend) * base_s, 6)
            h.score = h.rerank_score
        return sorted(hits, key=lambda x: x.score, reverse=True)
    except Exception:
        return heuristic_rerank(query, hits)


def rerank_hits(query: str, hits: list["Hit"], mode: str = "heuristic", client=None) -> list["Hit"]:
    key = (mode or "none").strip().lower()
    if key not in RERANK_MODES:
        raise ValueError(f"Unknown rerank mode {mode!r}. Choose one of: {', '.join(RERANK_MODES)}")
    if key == "none":
        return hits
    if key == "heuristic":
        return heuristic_rerank(query, hits)
    return llm_rerank(query, hits, client)
