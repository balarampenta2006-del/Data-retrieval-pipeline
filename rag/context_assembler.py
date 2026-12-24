"""Context assembly: deduplication, token/character budgeting, and structured citations."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from .retrieval import Hit

_WORD = re.compile(r"\w+", re.UNICODE)


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


@dataclass
class AssembledContext:
    hits: list["Hit"] = field(default_factory=list)
    context_text: str = ""
    citations: list[dict] = field(default_factory=list)
    dropped_duplicates: int = 0
    dropped_budget: int = 0
    total_chars: int = 0
    approx_tokens: int = 0


def assemble_context(
    hits: list["Hit"],
    *,
    max_chars: int = 6000,
    max_tokens: Optional[int] = None,
    dedup_threshold: float = 0.75,
) -> AssembledContext:
    """Deduplicate overlapping chunks, enforce char/token budgets, and format citations."""
    char_budget = max_chars
    if max_tokens is not None:
        char_budget = min(char_budget, max_tokens * 4)

    kept: list["Hit"] = []
    kept_tokens: list[set[str]] = []
    blocks: list[str] = []
    citations: list[dict] = []
    dropped_dups = 0
    dropped_budget = 0
    used_chars = 0

    for h in hits:
        text_norm = h.chunk.text.strip()
        if not text_norm:
            continue
        toks = set(_WORD.findall(text_norm.lower()))

        is_dup = False
        for prev_hit, prev_toks in zip(kept, kept_tokens):
            prev_text = prev_hit.chunk.text.strip()
            if text_norm in prev_text or prev_text in text_norm or _jaccard(toks, prev_toks) >= dedup_threshold:
                is_dup = True
                break
        if is_dup:
            dropped_dups += 1
            continue

        idx = len(kept) + 1
        page_str = f" (page {h.chunk.page})" if h.chunk.page else ""
        header = f"[{idx}] Source: {h.chunk.doc_name}{page_str} [chunk#{h.chunk.id}]"
        block = f"{header}\n{text_norm}"
        sep_len = 2 if blocks else 0

        if used_chars + sep_len + len(block) > char_budget:
            # Always keep at least 1 hit (truncated if needed) when nothing has been added yet
            if not kept and char_budget > len(header) + 20:
                avail = char_budget - len(header) - 2
                block = f"{header}\n{text_norm[:avail].rstrip()}…"
            else:
                dropped_budget += 1
                continue

        kept.append(h)
        kept_tokens.append(toks)
        blocks.append(block)
        used_chars += sep_len + len(block)
        citations.append(h.to_dict(idx))

    context_text = "\n\n".join(blocks)
    return AssembledContext(
        hits=kept,
        context_text=context_text,
        citations=citations,
        dropped_duplicates=dropped_dups,
        dropped_budget=dropped_budget,
        total_chars=len(context_text),
        approx_tokens=max(1, len(context_text) // 4) if context_text else 0,
    )
