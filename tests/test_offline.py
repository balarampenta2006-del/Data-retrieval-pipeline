"""Offline tests for the Week 02 Data Retrieval Pipeline (no API key needed)."""
import hashlib
import re
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.config import Settings  # noqa: E402
from rag.context_assembler import assemble_context  # noqa: E402
from rag.evaluation import evaluate_retriever, ndcg_at_k, recall_at_k, reciprocal_rank  # noqa: E402
from rag.pipeline import IngestionPipeline, RAGPipeline  # noqa: E402
from rag.query_processor import QueryProcessor, normalize_query  # noqa: E402
from rag.retrieval import Hit, HybridRetriever  # noqa: E402
from rag.store import Chunk, MetadataFilter, VectorStore  # noqa: E402

DIM = 128


class FakeClient:
    """Deterministic hashed bag-of-words embedder for offline testing."""
    dim = DIM

    def embed(self, texts, task_type="RETRIEVAL_DOCUMENT", progress=None):
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"\w+", t.lower()):
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1
        n = np.linalg.norm(out, axis=1, keepdims=True)
        n[n == 0] = 1
        return out / n

    def generate(self, prompt, system=None, temperature=0.0):
        if "JSON scores" in prompt:
            return "[9, 3, 7]"
        return "hybrid retrieval FAISS BM25"

    def generate_stream(self, prompt, system=None, temperature=0.2):
        yield "fake answer [1]"


def make_settings(tmp: Path) -> Settings:
    return replace(
        Settings.from_env(),
        data_dir=tmp,
        embed_dim=DIM,
        chunking_strategy="recursive",
        chunk_size=400,
        chunk_overlap=60,
        log_traces=True,
    )


def test_query_normalization_and_modes():
    assert normalize_query("  What\u2019s   \u201cRAG\u201d\u2014explain?  ") == "What's \"RAG\"-explain?"
    qp = QueryProcessor(FakeClient())
    pq = qp.process("  Reciprocal   Rank Fusion  ", mode="expand")
    assert pq.normalized == "Reciprocal Rank Fusion"
    assert len(pq.search_queries) >= 1


def test_metadata_filtering_and_hybrid_retrieval():
    with tempfile.TemporaryDirectory() as d:
        s = make_settings(Path(d))
        client = FakeClient()
        store = VectorStore(s.index_dir, DIM)
        try:
            ing = IngestionPipeline(store, client, s)

            sample = Path(__file__).resolve().parent.parent / "data/sample/rag_overview.md"
            res = ing.ingest_path(sample, tenant="alpha", tags=["rag", "retrieval"], progress=lambda *_: None)
            assert res.status == "ingested" and res.n_chunks >= 2

            rag = RAGPipeline(store, client, s)

            # Matching metadata filter
            flt_ok = MetadataFilter(doc_types=["md"], tenant="alpha", tags=["rag"])
            out = rag.retrieve_with_trace("Reciprocal Rank Fusion", top_k=3, filters=flt_ok, rerank_mode="heuristic")
            assert out.hits and any("Reciprocal Rank Fusion" in h.chunk.text for h in out.hits)
            assert out.trace.filters_active is True
            assert out.trace.timings_ms["total_ms"] >= 0
            assert (s.logs_dir / "retrieval_traces.jsonl").exists()

            # Non-matching metadata filter -> empty fallback
            flt_miss = MetadataFilter(tenant="other_tenant")
            out_empty = rag.retrieve_with_trace("Reciprocal Rank Fusion", filters=flt_miss)
            assert out_empty.hits == []
            assert out_empty.trace.low_confidence is True
            assert out_empty.trace.empty_reason == "no_matching_metadata"
            assert "low-confidence" in "".join(rag.stream_answer("q", out_empty)).lower()

            # Low-confidence score threshold fallback
            out_low = rag.retrieve_with_trace("Reciprocal Rank Fusion", min_score=2.0)
            assert out_low.hits == [] and out_low.trace.low_confidence is True
        finally:
            store.close()


def test_context_assembly_dedup_and_budget():
    c1 = Chunk(id=1, doc_id=1, doc_name="a.md", chunk_idx=0, page=1, text="FAISS performs fast vector similarity search over dense embeddings.")
    c2 = Chunk(id=2, doc_id=1, doc_name="a.md", chunk_idx=1, page=1, text="FAISS performs fast vector similarity search over dense embeddings.")
    c3 = Chunk(id=3, doc_id=2, doc_name="b.md", chunk_idx=0, page=2, text="BM25 ranks documents by term frequency and inverse document frequency. " * 20)

    assembled = assemble_context([Hit(c1, 0.9), Hit(c2, 0.8), Hit(c3, 0.7)], max_chars=250, dedup_threshold=0.75)
    assert len(assembled.hits) == 1
    assert assembled.dropped_duplicates == 1
    assert assembled.dropped_budget == 1
    assert "[1] Source: a.md (page 1) [chunk#1]" in assembled.context_text


def test_evaluation_metrics_and_harness():
    assert recall_at_k(["a", "b", "c"], {"a", "c"}, 2) == 0.5
    assert reciprocal_rank(["x", "a", "b"], {"a"}) == 0.5
    assert ndcg_at_k(["a", "b"], {"a"}, 2) == 1.0

    with tempfile.TemporaryDirectory() as d:
        s = make_settings(Path(d))
        client = FakeClient()
        store = VectorStore(s.index_dir, DIM)
        ing = IngestionPipeline(store, client, s)
        sample = Path(__file__).resolve().parent.parent / "data/sample/rag_overview.md"
        ing.ingest_path(sample, tenant="default", progress=lambda *_: None)

        retriever = HybridRetriever(store, client, s)
        gold = Path(__file__).resolve().parent.parent / "data/eval/gold_set.json"
        summary = evaluate_retriever(retriever, gold, k=5, rerank_mode="heuristic")
        assert summary.total_cases == 5
        assert summary.mean_recall >= 0.8
        assert summary.mrr >= 0.8
        assert summary.fallback_accuracy == 1.0
        store.close()


if __name__ == "__main__":
    test_query_normalization_and_modes()
    test_metadata_filtering_and_hybrid_retrieval()
    test_context_assembly_dedup_and_budget()
    test_evaluation_metrics_and_harness()
    print("All Week 02 retrieval pipeline offline tests passed ✅")
