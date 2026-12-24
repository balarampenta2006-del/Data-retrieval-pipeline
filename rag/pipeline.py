"""High-level pipelines: ingestion (with metadata) and RAG retrieval/generation."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Optional

from .chunking import create_chunker
from .config import Settings
from .loaders import load_file
from .retrieval import Hit, HybridRetriever, RetrievalResult
from .store import VectorStore

ProgressFn = Callable[[str, float], None]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class IngestResult:
    name: str
    status: str  # "ingested" | "skipped" | "empty"
    n_chunks: int = 0


# ============================================================================ ingestion
class IngestionPipeline:
    def __init__(self, store: VectorStore, client, settings: Settings):
        self.store, self.client, self.s = store, client, settings

    def ingest_path(
        self,
        path: str | Path,
        name: Optional[str] = None,
        force: bool = False,
        progress: Optional[ProgressFn] = None,
        *,
        tenant: str = "default",
        source: Optional[str] = None,
        tags: Optional[list[str]] = None,
    ) -> IngestResult:
        progress = progress or (lambda stage, frac: None)
        path = Path(path)
        name = name or path.name
        digest = sha256_file(path)

        existing = self.store.get_document(name)
        if existing and existing["sha256"] == digest and not force:
            return IngestResult(name, "skipped", existing["n_chunks"])

        progress("Reading file", 0.02)
        segments = load_file(path)

        chunker = create_chunker(
            self.s.chunking_strategy,
            embed_fn=lambda texts: self.client.embed(texts, "SEMANTIC_SIMILARITY"),
            breakpoint_percentile=self.s.breakpoint_percentile,
            buffer_size=self.s.buffer_size,
            min_chunk_chars=self.s.min_chunk_chars,
            max_chunk_chars=self.s.max_chunk_chars,
            overlap_sentences=self.s.overlap_sentences,
            chunk_size=self.s.chunk_size,
            chunk_overlap=self.s.chunk_overlap,
        )

        pieces: list[dict] = []
        for i, seg in enumerate(segments):
            progress(
                f"Chunking ({self.s.chunking_strategy}) ({i + 1}/{len(segments)})",
                0.05 + 0.55 * i / max(len(segments), 1),
            )
            for text in chunker.split(seg.text):
                pieces.append({"text": text, "page": seg.page})
        if not pieces:
            return IngestResult(name, "empty", 0)
        for i, p in enumerate(pieces):
            p["chunk_idx"] = i

        progress("Embedding chunks", 0.65)
        embeddings = self.client.embed(
            [p["text"] for p in pieces],
            "RETRIEVAL_DOCUMENT",
            progress=lambda done, total: progress("Embedding chunks", 0.65 + 0.3 * done / total),
        )

        progress("Saving to FAISS + SQLite", 0.97)
        self.store.add_document(
            name,
            digest,
            pieces,
            embeddings,
            doc_type=path.suffix.lstrip(".").lower(),
            source=source or str(path),
            tenant=tenant,
            tags=tags,
        )
        progress("Done", 1.0)
        return IngestResult(name, "ingested", len(pieces))


# ============================================================================ question answering
SYSTEM_PROMPT = (
    "You are a precise assistant that answers questions using ONLY the provided context excerpts.\n"
    "- Cite the excerpts you use inline like [1], [2].\n"
    "- If the context does not contain the answer, say you could not find it in the documents; do not guess.\n"
    "- Be concise and well-structured. Use Markdown where it helps."
)


class RAGPipeline:
    def __init__(self, store: VectorStore, client, settings: Settings):
        self.store, self.client, self.s = store, client, settings
        self.retriever = HybridRetriever(store, client, settings)

    def condense_question(self, question: str, history: list[dict]) -> str:
        return self.retriever.query_processor.condense_followup(question, history)

    def retrieve_with_trace(self, query: str, **kwargs) -> RetrievalResult:
        return self.retriever.retrieve_with_trace(query, **kwargs)

    def retrieve(self, query: str, **kwargs) -> list[Hit]:
        return self.retriever.retrieve(query, **kwargs)

    @staticmethod
    def build_prompt(question: str, context_text: str, history: Optional[list[dict]] = None) -> str:
        convo = ""
        if history:
            convo = "Recent conversation:\n" + "\n".join(
                f"{m['role'].capitalize()}: {m['content'][:500]}" for m in history[-4:]
            ) + "\n\n"
        return f"Context excerpts:\n{context_text}\n\n{convo}Question: {question}\n\nAnswer:"

    def stream_answer(
        self,
        question: str,
        result_or_hits: RetrievalResult | list[Hit],
        history: Optional[list[dict]] = None,
    ) -> Iterator[str]:
        if isinstance(result_or_hits, RetrievalResult):
            if result_or_hits.trace.low_confidence or not result_or_hits.hits:
                yield "I couldn't find sufficiently relevant information in the indexed documents (low-confidence / empty retrieval fallback)."
                return
            context_text = result_or_hits.context.context_text
        else:
            if not result_or_hits:
                yield "I couldn't find anything relevant in the indexed documents."
                return
            context_text = "\n\n".join(
                f"[{i}] Source: {h.chunk.doc_name}" + (f" (page {h.chunk.page})" if h.chunk.page else "") + f"\n{h.chunk.text}"
                for i, h in enumerate(result_or_hits, 1)
            )
        yield from self.client.generate_stream(self.build_prompt(question, context_text, history), system=SYSTEM_PROMPT)
