"""Query processing & normalization: cleaning, optional expansion, HyDE, and follow-up rewriting."""
from __future__ import annotations

import re
import time
import unicodedata
from dataclasses import dataclass, field
from typing import Optional

QUERY_MODES: tuple[str, ...] = ("none", "expand", "hyde")

_WHITESPACE = re.compile(r"\s+")
_PUNCT_MAP = str.maketrans({
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u00a0": " ",
})


def normalize_query(query: str) -> str:
    """Standardize Unicode, quotes/dashes, and whitespace without altering technical tokens."""
    text = unicodedata.normalize("NFKC", query).translate(_PUNCT_MAP)
    text = _WHITESPACE.sub(" ", text).strip()
    return text


@dataclass
class ProcessedQuery:
    original: str
    normalized: str
    search_queries: list[str] = field(default_factory=list)
    mode: str = "none"
    latency_ms: float = 0.0


class QueryProcessor:
    """Prepares incoming user queries for dense + sparse retrieval."""

    def __init__(self, client=None):
        self.client = client

    def condense_followup(self, query: str, history: Optional[list[dict]] = None) -> str:
        """Rewrite a conversational follow-up into a standalone search query."""
        cleaned = normalize_query(query)
        if not history or self.client is None:
            return cleaned
        convo = "\n".join(f"{m['role'].capitalize()}: {m['content'][:600]}" for m in history[-6:])
        prompt = (
            "Rewrite the follow-up question as a standalone search query using the chat history for context. "
            "Return ONLY the rewritten question.\n\n"
            f"Chat history:\n{convo}\n\nFollow-up question: {cleaned}\n\nStandalone question:"
        )
        try:
            rewritten = self.client.generate(prompt)
            return normalize_query(rewritten) if rewritten else cleaned
        except Exception:
            return cleaned

    def process(self, query: str, mode: str = "none") -> ProcessedQuery:
        t0 = time.perf_counter()
        normalized = normalize_query(query)
        if not normalized:
            return ProcessedQuery(original=query, normalized="", search_queries=[], mode=mode, latency_ms=0.0)

        mode_key = (mode or "none").strip().lower()
        if mode_key not in QUERY_MODES:
            raise ValueError(f"Unknown query mode {mode!r}. Choose one of: {', '.join(QUERY_MODES)}")

        queries = [normalized]
        if mode_key == "expand" and self.client is not None:
            queries.extend(self._expand(normalized))
        elif mode_key == "hyde" and self.client is not None:
            hyp = self._hyde(normalized)
            if hyp:
                queries.append(hyp)

        # Deduplicate while preserving order
        seen: set[str] = set()
        unique: list[str] = []
        for q in queries:
            if q and q not in seen:
                seen.add(q)
                unique.append(q)

        ms = (time.perf_counter() - t0) * 1000.0
        return ProcessedQuery(
            original=query,
            normalized=normalized,
            search_queries=unique,
            mode=mode_key,
            latency_ms=round(ms, 2),
        )

    def _expand(self, query: str) -> list[str]:
        prompt = (
            "Generate 2 concise alternative search queries (synonyms or related technical phrasing) "
            "for the question below. Return one query per line with no numbering or bullets.\n\n"
            f"Question: {query}"
        )
        try:
            raw = self.client.generate(prompt, temperature=0.2)
            variants = [normalize_query(line.lstrip("-*0123456789. ")) for line in raw.splitlines()]
            return [v for v in variants if v][:2]
        except Exception:
            return []

    def _hyde(self, query: str) -> str:
        prompt = (
            "Write a short, factual 2-3 sentence passage that would directly answer the question below. "
            "Do not include disclaimers.\n\n"
            f"Question: {query}"
        )
        try:
            return normalize_query(self.client.generate(prompt, temperature=0.2))
        except Exception:
            return ""
