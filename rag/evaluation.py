"""Retrieval evaluation harness: Recall@k, MRR, nDCG@k, Hit Rate, and empty/fallback checks."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .retrieval import HybridRetriever
from .store import MetadataFilter


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 1.0 if not retrieved else 0.0
    top = set(retrieved[:k])
    return len(top & relevant) / len(relevant)


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    for rank, item in enumerate(retrieved, 1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 1.0 if not retrieved else 0.0
    dcg = 0.0
    for i, item in enumerate(retrieved[:k], 1):
        if item in relevant:
            dcg += 1.0 / math.log2(i + 1)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


@dataclass
class EvalCaseResult:
    query: str
    recall_at_k: float
    mrr: float
    ndcg_at_k: float
    hit: bool
    fallback_ok: bool
    latency_ms: float
    retrieved_sources: list[str] = field(default_factory=list)


@dataclass
class EvalSummary:
    k: int
    total_cases: int
    mean_recall: float
    mrr: float
    mean_ndcg: float
    hit_rate: float
    fallback_accuracy: float
    mean_latency_ms: float
    cases: list[EvalCaseResult] = field(default_factory=list)


def evaluate_retriever(
    retriever: HybridRetriever,
    gold_path: str | Path,
    *,
    k: int = 5,
    alpha: Optional[float] = None,
    fusion: Optional[str] = None,
    query_mode: Optional[str] = None,
    rerank_mode: Optional[str] = None,
    min_score: float = 0.0,
) -> EvalSummary:
    """Evaluate `retriever` against a gold-set JSON file.

    Each entry in the JSON array supports:
      - ``query``: str
      - ``expected_keywords``: list[str] (any chunk containing all keywords counts as relevant)
      - ``expected_sources``: list[str] (optional doc_name filter for relevance)
      - ``expect_empty``: bool (optional: tests low-confidence / empty fallback)
      - ``filter``: dict (optional MetadataFilter kwargs)
    """
    cases_raw = json.loads(Path(gold_path).read_text(encoding="utf-8"))
    results: list[EvalCaseResult] = []

    for item in cases_raw:
        query = item["query"]
        expect_empty = bool(item.get("expect_empty", False))
        flt = MetadataFilter(**item["filter"]) if item.get("filter") else None

        res = retriever.retrieve_with_trace(
            query,
            top_k=k,
            alpha=alpha,
            fusion=fusion,
            query_mode=query_mode,
            rerank_mode=rerank_mode,
            filters=flt,
            min_score=min_score,
        )

        # Label each hit with a canonical ID: "doc_name#chunk_idx"
        retrieved_ids: list[str] = []
        relevant_ids: set[str] = set()
        expected_kws = [kw.lower() for kw in item.get("expected_keywords", [])]
        expected_srcs = set(item.get("expected_sources", []))

        for h in res.hits:
            label = f"{h.chunk.doc_name}#{h.chunk.chunk_idx}"
            retrieved_ids.append(label)
            txt = h.chunk.text.lower()
            src_ok = (not expected_srcs) or (h.chunk.doc_name in expected_srcs)
            kw_ok = all(kw in txt for kw in expected_kws) if expected_kws else bool(expected_srcs)
            if src_ok and kw_ok:
                relevant_ids.add(label)

        if expect_empty:
            fallback_ok = res.trace.low_confidence or len(res.hits) == 0
            rec = 1.0 if fallback_ok else 0.0
            rr = 1.0 if fallback_ok else 0.0
            ndcg = 1.0 if fallback_ok else 0.0
            hit = fallback_ok
        else:
            fallback_ok = not res.trace.low_confidence
            # If no retrieved hit matched, there is still >=1 expected item in gold set -> recall/MRR/nDCG = 0
            gold_set = relevant_ids if relevant_ids else {"__missing__"}
            rec = recall_at_k(retrieved_ids, gold_set, k)
            rr = reciprocal_rank(retrieved_ids, gold_set)
            ndcg = ndcg_at_k(retrieved_ids, gold_set, k)
            hit = len(relevant_ids) > 0

        results.append(
            EvalCaseResult(
                query=query,
                recall_at_k=round(rec, 4),
                mrr=round(rr, 4),
                ndcg_at_k=round(ndcg, 4),
                hit=hit,
                fallback_ok=fallback_ok,
                latency_ms=res.trace.timings_ms.get("total_ms", 0.0),
                retrieved_sources=retrieved_ids,
            )
        )

    n = max(len(results), 1)
    return EvalSummary(
        k=k,
        total_cases=len(results),
        mean_recall=round(sum(r.recall_at_k for r in results) / n, 4),
        mrr=round(sum(r.mrr for r in results) / n, 4),
        mean_ndcg=round(sum(r.ndcg_at_k for r in results) / n, 4),
        hit_rate=round(sum(1 for r in results if r.hit) / n, 4),
        fallback_accuracy=round(sum(1 for r in results if r.fallback_ok) / n, 4),
        mean_latency_ms=round(sum(r.latency_ms for r in results) / n, 2),
        cases=results,
    )
