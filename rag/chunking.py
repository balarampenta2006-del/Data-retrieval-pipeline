"""Chunking strategies for the RAG ingestion pipeline.

Supported strategies
--------------------
- ``semantic``  : Sentence-window embeddings + cosine-distance breakpoint splitting.
- ``recursive`` : Hierarchical separator splitting (paragraphs -> lines -> sentences -> words -> chars).
- ``fixed``     : Fixed-size character windows with configurable overlap.
- ``sentence``  : Sentence-boundary packing up to ``max_chunk_chars`` with sentence overlap.
- ``paragraph`` : Paragraph / blank-line splitting with size enforcement and merging.
"""
from __future__ import annotations

import re
from typing import Callable, Protocol

import numpy as np

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_PARA_SPLIT = re.compile(r"\n\s*\n")

EmbedFn = Callable[[list[str]], np.ndarray]  # must return L2-normalised rows

CHUNKING_STRATEGIES: tuple[str, ...] = (
    "semantic",
    "recursive",
    "fixed",
    "sentence",
    "paragraph",
)


class Chunker(Protocol):
    """Common interface implemented by all chunking strategies."""

    def split(self, text: str) -> list[str]:
        ...


def _chars(sentences: list[str]) -> int:
    return sum(len(s) for s in sentences) + max(len(sentences) - 1, 0)


def split_sentences(text: str, max_chars: int = 1800) -> list[str]:
    sentences: list[str] = []
    for para in _PARA_SPLIT.split(text):
        para = re.sub(r"\s+", " ", para).strip()
        if not para:
            continue
        for s in _SENT_SPLIT.split(para):
            s = s.strip()
            if not s:
                continue
            while len(s) > max_chars:  # hard-split pathological sentences
                cut = s.rfind(" ", 0, max_chars)
                cut = cut if cut > 0 else max_chars
                sentences.append(s[:cut].strip())
                s = s[cut:].strip()
            if s:
                sentences.append(s)
    return sentences


def _enforce_sentence_group_sizes(
    groups: list[list[str]],
    min_chars: int,
    max_chars: int,
) -> list[list[str]]:
    """Split oversized sentence groups and merge undersized ones."""
    sized: list[list[str]] = []
    for g in groups:
        cur: list[str] = []
        for s in g:
            if cur and _chars(cur + [s]) > max_chars:
                sized.append(cur)
                cur = []
            cur.append(s)
        if cur:
            sized.append(cur)

    merged: list[list[str]] = []
    for g in sized:
        if merged and _chars(merged[-1]) < min_chars and _chars(merged[-1] + g) <= max_chars:
            merged[-1] = merged[-1] + g
        else:
            merged.append(g)
    if len(merged) > 1 and _chars(merged[-1]) < min_chars and _chars(merged[-2] + merged[-1]) <= max_chars:
        merged[-2] = merged[-2] + merged.pop()
    return merged


def _render_sentence_groups(groups: list[list[str]], overlap_sentences: int) -> list[str]:
    """Render sentence groups to strings, optionally prepending overlap from the prior group."""
    chunks: list[str] = []
    for i, g in enumerate(groups):
        prefix = groups[i - 1][-overlap_sentences:] if (i > 0 and overlap_sentences > 0) else []
        chunks.append(" ".join(prefix + g))
    return chunks


# ---------------------------------------------------------------------------
# 1. Semantic chunking
# ---------------------------------------------------------------------------
class SemanticChunker:
    """Split text at topic-shift breakpoints using sentence-window embeddings."""

    def __init__(
        self,
        embed_fn: EmbedFn,
        *,
        breakpoint_percentile: float = 90.0,
        buffer_size: int = 1,
        min_chunk_chars: int = 300,
        max_chunk_chars: int = 1800,
        overlap_sentences: int = 1,
    ):
        self.embed_fn = embed_fn
        self.percentile = breakpoint_percentile
        self.buffer = buffer_size
        self.min_chars = min_chunk_chars
        self.max_chars = max_chunk_chars
        self.overlap = overlap_sentences

    def split(self, text: str) -> list[str]:
        sentences = split_sentences(text, self.max_chars)
        if not sentences:
            return []
        if len(sentences) < 3:
            return [" ".join(sentences)]
        groups = self._semantic_groups(sentences)
        groups = _enforce_sentence_group_sizes(groups, self.min_chars, self.max_chars)
        return _render_sentence_groups(groups, self.overlap)

    def _semantic_groups(self, sentences: list[str]) -> list[list[str]]:
        n, b = len(sentences), self.buffer
        windows = [" ".join(sentences[max(0, i - b) : min(n, i + b + 1)]) for i in range(n)]
        emb = self.embed_fn(windows)
        distances = 1.0 - np.einsum("ij,ij->i", emb[:-1], emb[1:])
        threshold = np.percentile(distances, self.percentile)

        groups: list[list[str]] = []
        current = [sentences[0]]
        for i, d in enumerate(distances):
            if d > threshold:
                groups.append(current)
                current = []
            current.append(sentences[i + 1])
        groups.append(current)
        return groups


# ---------------------------------------------------------------------------
# 2. Fixed-size character chunking
# ---------------------------------------------------------------------------
class FixedSizeChunker:
    """Split text into fixed-size character windows with overlap."""

    def __init__(self, *, chunk_size: int = 1000, chunk_overlap: int = 200):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be > 0")
        if not (0 <= chunk_overlap < chunk_size):
            raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split(self, text: str) -> list[str]:
        cleaned = text.strip()
        if not cleaned:
            return []
        step = self.chunk_size - self.chunk_overlap
        chunks: list[str] = []
        start = 0
        while start < len(cleaned):
            end = start + self.chunk_size
            piece = cleaned[start:end].strip()
            if piece:
                chunks.append(piece)
            if end >= len(cleaned):
                break
            start += step
        return chunks


# ---------------------------------------------------------------------------
# 3. Recursive character chunking
# ---------------------------------------------------------------------------
class RecursiveCharacterChunker:
    """Recursively split text using a hierarchy of separators."""

    DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ", "")

    def __init__(
        self,
        *,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        separators: tuple[str, ...] = DEFAULT_SEPARATORS,
    ):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be > 0")
        if not (0 <= chunk_overlap < chunk_size):
            raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators

    def split(self, text: str) -> list[str]:
        cleaned = text.strip()
        if not cleaned:
            return []
        return self._split_recursive(cleaned, self.separators)

    def _split_recursive(self, text: str, separators: tuple[str, ...]) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []

        sep = ""
        remaining_seps: tuple[str, ...] = ()
        for idx, candidate in enumerate(separators):
            if candidate == "" or candidate in text:
                sep = candidate
                remaining_seps = separators[idx + 1 :]
                break

        raw_parts = list(text) if sep == "" else text.split(sep)
        # Re-attach sentence period if we split on ". "
        if sep == ". ":
            raw_parts = [
                f"{p}." if i < len(raw_parts) - 1 else p
                for i, p in enumerate(raw_parts)
            ]

        good_parts: list[str] = []
        final_chunks: list[str] = []
        joiner = "" if sep == "" else (" " if sep == ". " else sep)

        for part in raw_parts:
            if not part.strip():
                continue
            if len(part) <= self.chunk_size:
                good_parts.append(part.strip() if sep != "" else part)
            else:
                if good_parts:
                    final_chunks.extend(self._merge_parts(good_parts, joiner))
                    good_parts = []
                if remaining_seps:
                    final_chunks.extend(self._split_recursive(part, remaining_seps))
                else:
                    final_chunks.extend(
                        FixedSizeChunker(chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap).split(part)
                    )

        if good_parts:
            final_chunks.extend(self._merge_parts(good_parts, joiner))
        return final_chunks

    def _merge_parts(self, parts: list[str], joiner: str) -> list[str]:
        chunks: list[str] = []
        current: list[str] = []
        cur_len = 0

        for part in parts:
            add_len = len(part) + (len(joiner) if current else 0)
            if current and cur_len + add_len > self.chunk_size:
                chunk_text = joiner.join(current).strip()
                if chunk_text:
                    chunks.append(chunk_text)
                # Keep trailing parts that fit within chunk_overlap
                while current and cur_len > self.chunk_overlap:
                    removed = current.pop(0)
                    cur_len -= len(removed) + (len(joiner) if current else 0)
            current.append(part)
            cur_len = sum(len(p) for p in current) + len(joiner) * max(len(current) - 1, 0)

        if current:
            chunk_text = joiner.join(current).strip()
            if chunk_text:
                chunks.append(chunk_text)
        return chunks


# ---------------------------------------------------------------------------
# 4. Sentence-based chunking
# ---------------------------------------------------------------------------
class SentenceChunker:
    """Group sentences up to ``max_chunk_chars`` with sentence-level overlap."""

    def __init__(
        self,
        *,
        min_chunk_chars: int = 300,
        max_chunk_chars: int = 1800,
        overlap_sentences: int = 1,
    ):
        self.min_chars = min_chunk_chars
        self.max_chars = max_chunk_chars
        self.overlap = overlap_sentences

    def split(self, text: str) -> list[str]:
        sentences = split_sentences(text, self.max_chars)
        if not sentences:
            return []
        groups = _enforce_sentence_group_sizes([sentences], self.min_chars, self.max_chars)
        return _render_sentence_groups(groups, self.overlap)


# ---------------------------------------------------------------------------
# 5. Paragraph-based chunking
# ---------------------------------------------------------------------------
class ParagraphChunker:
    """Split on paragraph boundaries, merging short paragraphs and splitting long ones."""

    def __init__(
        self,
        *,
        min_chunk_chars: int = 300,
        max_chunk_chars: int = 1800,
        overlap_sentences: int = 0,
    ):
        self.min_chars = min_chunk_chars
        self.max_chars = max_chunk_chars
        self.overlap = overlap_sentences

    def split(self, text: str) -> list[str]:
        raw_paras = [re.sub(r"\s+", " ", p).strip() for p in _PARA_SPLIT.split(text)]
        raw_paras = [p for p in raw_paras if p]
        if not raw_paras:
            return []

        groups: list[list[str]] = []
        for para in raw_paras:
            if len(para) <= self.max_chars:
                groups.append([para])
            else:
                sents = split_sentences(para, self.max_chars)
                groups.extend(_enforce_sentence_group_sizes([sents], self.min_chars, self.max_chars))

        groups = _enforce_sentence_group_sizes(groups, self.min_chars, self.max_chars)
        if self.overlap <= 0:
            return ["\n\n".join(g) if len(g) > 1 else g[0] for g in groups]
        return _render_sentence_groups(groups, self.overlap)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
def create_chunker(
    strategy: str,
    *,
    embed_fn: EmbedFn | None = None,
    breakpoint_percentile: float = 90.0,
    buffer_size: int = 1,
    min_chunk_chars: int = 300,
    max_chunk_chars: int = 1800,
    overlap_sentences: int = 1,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> Chunker:
    """Instantiate a chunker by strategy name."""
    key = strategy.strip().lower()
    if key == "semantic":
        if embed_fn is None:
            raise ValueError("Semantic chunking requires an embed_fn")
        return SemanticChunker(
            embed_fn,
            breakpoint_percentile=breakpoint_percentile,
            buffer_size=buffer_size,
            min_chunk_chars=min_chunk_chars,
            max_chunk_chars=max_chunk_chars,
            overlap_sentences=overlap_sentences,
        )
    if key == "fixed":
        return FixedSizeChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if key == "recursive":
        return RecursiveCharacterChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if key == "sentence":
        return SentenceChunker(
            min_chunk_chars=min_chunk_chars,
            max_chunk_chars=max_chunk_chars,
            overlap_sentences=overlap_sentences,
        )
    if key == "paragraph":
        return ParagraphChunker(
            min_chunk_chars=min_chunk_chars,
            max_chunk_chars=max_chunk_chars,
            overlap_sentences=overlap_sentences,
        )
    raise ValueError(
        f"Unknown chunking strategy {strategy!r}. Choose one of: {', '.join(CHUNKING_STRATEGIES)}"
    )
