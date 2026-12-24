"""End-to-end Data Retrieval Pipeline:
query normalization/expansion -> metadata filtering -> dense + BM25 -> RRF/weighted fusion ->
reranking -> low-confidence check -> context assembly -> structured trace logging.
"""
from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
# pyrefly: ignore[missing-import]
from rank_bm25 import BM25Okapi

from .config import Settings
from .context_assembler import AssembledContext, assemble_context
from .query_processor import QueryProcessor
from .reranker import rerank_hits
from .store import Chunk, MetadataFilter, VectorStore

_TOKEN = re.compile(r"\w+", re.UNICODE)
_STOP = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with", "is", "are", "was", "were",
    "be", "been", "it", "this", "that", "these", "those", "as", "at", "by", "from", "what", "which",
    "who", "how", "do", "does", "did", "i", "you", "we", "they", "he", "she",
}


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


@dataclass
class Hit:
    chunk: Chunk
    score: float
    dense_score: Optional[float] = None
    dense_rank: Optional[int] = None
    bm25_score: Optional[float] = None
    bm25_rank: Optional[int] = None
    rerank_score: Optional[float] = None

    def to_dict(self, idx: int) -> dict:
        return {
            "n": idx,
            "chunk_id": self.chunk.id,
            "source": self.chunk.doc_name,
            "doc_type": self.chunk.doc_type,
            "tenant": self.chunk.tenant,
            "page": self.chunk.page,
            "text": self.chunk.text,
            "score": round(self.score, 4),
            "dense_score": round(self.dense_score, 4) if self.dense_score is not None else None,
            "dense_rank": self.dense_rank,
            "bm25_score": round(self.bm25_score, 4) if self.bm25_score is not None else None,
            "bm25_rank": self.bm25_rank,
            "rerank_score": round(self.rerank_score, 4) if self.rerank_score is not None else None,
        }


@dataclass
class RetrievalTrace:
    timestamp: str
    original_query: str
    normalized_query: str
    search_queries: list[str]
    query_mode: str
    fusion: str
    alpha: float
    rerank_mode: str
    filters_active: bool
    allowed_pool_size: Optional[int]
    dense_candidates: int
    bm25_candidates: int
    fused_candidates: int
    returned_hits: int
    chunk_ids: list[int]
    scores: list[float]
    dropped_duplicates: int = 0
    dropped_budget: int = 0
    low_confidence: bool = False
    empty_reason: Optional[str] = None
    timings_ms: dict[str, float] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


@dataclass
class RetrievalResult:
    hits: list[Hit]
    context: AssembledContext
    trace: RetrievalTrace


class HybridRetriever:
    def __init__(self, store: VectorStore, client, settings: Settings):
        self.store, self.client, self.s = store, client, settings
        self.query_processor = QueryProcessor(client)
        self._bm25: Optional[BM25Okapi] = None
        self._bm25_ids: list[int] = []
        self._sig: Optional[tuple[int, int]] = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ BM25 lifecycle
    def _ensure_bm25(self) -> None:
        with self._lock:
            sig = self.store.signature()
            if sig == self._sig:
                return
            rows = self.store.all_texts()
            self._bm25_ids = [r[0] for r in rows]
            self._bm25 = BM25Okapi([tokenize(t) or ["_"] for _, t in rows]) if rows else None
            self._sig = sig

    def _sparse(
        self,
        queries: list[str],
        k: int,
        allowed_ids: Optional[set[int]] = None,
    ) -> list[tuple[int, float]]:
        self._ensure_bm25()
        if self._bm25 is None:
            return []
        best: dict[int, float] = {}
        for q in queries:
            tokens = tokenize(q)
            if not tokens:
                continue
            scores = self._bm25.get_scores(tokens)
            order = np.argsort(-scores)
            kept = 0
            for i in order:
                if scores[i] <= 0:
                    break
                cid = self._bm25_ids[i]
                if allowed_ids is not None and cid not in allowed_ids:
                    continue
                s = float(scores[i])
                if cid not in best or s > best[cid]:
                    best[cid] = s
                kept += 1
                if kept >= k:
                    break
        return sorted(best.items(), key=lambda kv: kv[1], reverse=True)[:k]

    def _dense(
        self,
        queries: list[str],
        k: int,
        allowed_ids: Optional[set[int]] = None,
    ) -> list[tuple[int, float]]:
        total = self.store.stats()["vectors"]
        if total == 0 or not queries:
            return []
        # If metadata filter narrows the pool, over-fetch so enough filtered hits survive
        search_k = total if allowed_ids is not None else min(k, total)
        qvecs = self.client.embed(queries, "RETRIEVAL_QUERY")
        best: dict[int, float] = {}
        for qvec in qvecs:
            for cid, score in self.store.search(qvec, search_k):
                if allowed_ids is not None and cid not in allowed_ids:
                    continue
                if cid not in best or score > best[cid]:
                    best[cid] = score
        return sorted(best.items(), key=lambda kv: kv[1], reverse=True)[:k]

    # ------------------------------------------------------------------ public
    def retrieve_with_trace(
        self,
        query: str,
        *,
        top_k: Optional[int] = None,
        alpha: Optional[float] = None,
        fusion: Optional[str] = None,
        query_mode: Optional[str] = None,
        rerank_mode: Optional[str] = None,
        filters: Optional[MetadataFilter] = None,
        min_score: Optional[float] = None,
        max_context_chars: Optional[int] = None,
    ) -> RetrievalResult:
        t_start = time.perf_counter()
        top_k = top_k or self.s.top_k
        alpha = self.s.alpha if alpha is None else alpha
        fusion = fusion or self.s.fusion
        query_mode = query_mode or self.s.query_mode
        rerank_mode = rerank_mode or self.s.rerank_mode
        min_score = self.s.min_score if min_score is None else min_score
        max_context_chars = max_context_chars or self.s.max_context_chars

        # 1. Query processing & normalization
        pq = self.query_processor.process(query, mode=query_mode)
        if not pq.search_queries:
            trace = RetrievalTrace(
                timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                original_query=query,
                normalized_query="",
                search_queries=[],
                query_mode=pq.mode,
                fusion=fusion,
                alpha=alpha,
                rerank_mode=rerank_mode,
                filters_active=bool(filters and filters.is_active()),
                allowed_pool_size=0,
                dense_candidates=0,
                bm25_candidates=0,
                fused_candidates=0,
                returned_hits=0,
                chunk_ids=[],
                scores=[],
                low_confidence=True,
                empty_reason="empty_query",
                timings_ms={"total_ms": round((time.perf_counter() - t_start) * 1000, 2)},
            )
            self._write_trace(trace)
            return RetrievalResult(hits=[], context=assemble_context([]), trace=trace)

        # 2. Metadata filtering
        t0 = time.perf_counter()
        allowed_ids = self.store.filter_chunk_ids(filters)
        filter_ms = (time.perf_counter() - t0) * 1000.0
        if allowed_ids is not None and len(allowed_ids) == 0:
            trace = RetrievalTrace(
                timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                original_query=query,
                normalized_query=pq.normalized,
                search_queries=pq.search_queries,
                query_mode=pq.mode,
                fusion=fusion,
                alpha=alpha,
                rerank_mode=rerank_mode,
                filters_active=True,
                allowed_pool_size=0,
                dense_candidates=0,
                bm25_candidates=0,
                fused_candidates=0,
                returned_hits=0,
                chunk_ids=[],
                scores=[],
                low_confidence=True,
                empty_reason="no_matching_metadata",
                timings_ms={
                    "query_ms": pq.latency_ms,
                    "filter_ms": round(filter_ms, 2),
                    "total_ms": round((time.perf_counter() - t_start) * 1000, 2),
                },
            )
            self._write_trace(trace)
            return RetrievalResult(hits=[], context=assemble_context([]), trace=trace)

        fetch_k = max(top_k * self.s.candidate_multiplier, self.s.rerank_top_n, 20)

        # 3. Dense & sparse retrieval
        t0 = time.perf_counter()
        dense = self._dense(pq.search_queries, fetch_k, allowed_ids) if alpha > 0 else []
        dense_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        sparse = self._sparse(pq.search_queries, fetch_k, allowed_ids) if alpha < 1 else []
        bm25_ms = (time.perf_counter() - t0) * 1000.0

        # 4. Hybrid fusion
        t0 = time.perf_counter()
        d_rank = {cid: r for r, (cid, _) in enumerate(dense, 1)}
        s_rank = {cid: r for r, (cid, _) in enumerate(sparse, 1)}
        d_score, s_score = dict(dense), dict(sparse)
        candidates = set(d_rank) | set(s_rank)

        fused: dict[int, float] = {}
        if fusion == "weighted":
            def norm(m: dict[int, float]) -> dict[int, float]:
                if not m:
                    return {}
                lo, hi = min(m.values()), max(m.values())
                return {k: (v - lo) / (hi - lo) if hi > lo else 1.0 for k, v in m.items()}

            dn, sn = norm(d_score), norm(s_score)
            for cid in candidates:
                fused[cid] = alpha * dn.get(cid, 0.0) + (1 - alpha) * sn.get(cid, 0.0)
        else:
            k_rrf = self.s.rrf_k
            for cid in candidates:
                fused[cid] = (
                    alpha * (1 / (k_rrf + d_rank[cid]) if cid in d_rank else 0.0)
                    + (1 - alpha) * (1 / (k_rrf + s_rank[cid]) if cid in s_rank else 0.0)
                )

        pool_n = max(top_k, self.s.rerank_top_n) if rerank_mode != "none" else top_k
        top_fused = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:pool_n]
        chunks = self.store.get_chunks([cid for cid, _ in top_fused])
        hits = [
            Hit(
                chunk=chunks[cid],
                score=score,
                dense_score=d_score.get(cid),
                dense_rank=d_rank.get(cid),
                bm25_score=s_score.get(cid),
                bm25_rank=s_rank.get(cid),
            )
            for cid, score in top_fused
            if cid in chunks
        ]
        fusion_ms = (time.perf_counter() - t0) * 1000.0

        # 5. Re-ranking
        t0 = time.perf_counter()
        hits = rerank_hits(pq.normalized, hits, mode=rerank_mode, client=self.client)
        rerank_ms = (time.perf_counter() - t0) * 1000.0

        # 6. Low-confidence cutoff & top_k slice
        if min_score > 0:
            hits = [h for h in hits if h.score >= min_score]
        hits = hits[:top_k]

        # 7. Context assembly (deduplication + token/char budget + citations)
        t0 = time.perf_counter()
        context = assemble_context(
            hits,
            max_chars=max_context_chars,
            dedup_threshold=self.s.dedup_threshold,
        )
        assembly_ms = (time.perf_counter() - t0) * 1000.0

        final_hits = context.hits
        low_conf = len(final_hits) == 0
        empty_reason = "below_min_score_or_empty_corpus" if low_conf else None

        trace = RetrievalTrace(
            timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            original_query=query,
            normalized_query=pq.normalized,
            search_queries=pq.search_queries,
            query_mode=pq.mode,
            fusion=fusion,
            alpha=alpha,
            rerank_mode=rerank_mode,
            filters_active=bool(filters and filters.is_active()),
            allowed_pool_size=len(allowed_ids) if allowed_ids is not None else None,
            dense_candidates=len(dense),
            bm25_candidates=len(sparse),
            fused_candidates=len(candidates),
            returned_hits=len(final_hits),
            chunk_ids=[h.chunk.id for h in final_hits],
            scores=[round(h.score, 4) for h in final_hits],
            dropped_duplicates=context.dropped_duplicates,
            dropped_budget=context.dropped_budget,
            low_confidence=low_conf,
            empty_reason=empty_reason,
            timings_ms={
                "query_ms": pq.latency_ms,
                "filter_ms": round(filter_ms, 2),
                "dense_ms": round(dense_ms, 2),
                "bm25_ms": round(bm25_ms, 2),
                "fusion_ms": round(fusion_ms, 2),
                "rerank_ms": round(rerank_ms, 2),
                "assembly_ms": round(assembly_ms, 2),
                "total_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
            },
        )
        self._write_trace(trace)
        return RetrievalResult(hits=final_hits, context=context, trace=trace)

    def retrieve(self, query: str, **kwargs) -> list[Hit]:
        """Convenience wrapper returning just the final ranked hits."""
        return self.retrieve_with_trace(query, **kwargs).hits

    def _write_trace(self, trace: RetrievalTrace) -> None:
        if not self.s.log_traces:
            return
        try:
            self.s.logs_dir.mkdir(parents=True, exist_ok=True)
            log_file = Path(self.s.logs_dir) / "retrieval_traces.jsonl"
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(trace.to_json() + "\n")
        except Exception:
            pass
