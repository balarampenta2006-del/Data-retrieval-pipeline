"""Persistent vector + metadata store backed by FAISS (IndexFlatIP) and SQLite."""
from __future__ import annotations

import os
import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

# pyrefly: ignore[missing-import]
import faiss
import numpy as np


@dataclass
class Chunk:
    id: int
    doc_id: int
    doc_name: str
    chunk_idx: int
    page: Optional[int]
    text: str
    doc_type: str = ""
    source: str = ""
    tenant: str = "default"
    tags: str = ""
    created_at: str = ""


@dataclass
class MetadataFilter:
    """Scoping filters applied before or alongside retrieval ranking."""

    doc_names: list[str] = field(default_factory=list)
    doc_types: list[str] = field(default_factory=list)
    tenant: Optional[str] = None
    source: Optional[str] = None
    date_from: Optional[str] = None  # ISO prefix e.g. "2026-12-01"
    date_to: Optional[str] = None    # ISO prefix e.g. "2026-12-31"
    tags: list[str] = field(default_factory=list)
    page_min: Optional[int] = None
    page_max: Optional[int] = None

    def is_active(self) -> bool:
        return any([
            self.doc_names,
            self.doc_types,
            self.tenant,
            self.source,
            self.date_from,
            self.date_to,
            self.tags,
            self.page_min is not None,
            self.page_max is not None,
        ])


class VectorStore:
    """SQLite holds text, metadata and raw vectors (source of truth); FAISS is rebuilt if missing."""

    def __init__(self, index_dir: Path, dim: int):
        self.dir = Path(index_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.dim = dim
        self.index_path = self.dir / "faiss.index"
        self.lock = threading.RLock()
        self.conn = sqlite3.connect(self.dir / "chunks.db", check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_db()
        self.index = self._load_or_rebuild()

    # ------------------------------------------------------------------ setup
    def _init_db(self) -> None:
        with self.lock:
            self.conn.executescript(
                """
                PRAGMA foreign_keys = ON;
                PRAGMA journal_mode = WAL;
                CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
                CREATE TABLE IF NOT EXISTS documents(
                    doc_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT UNIQUE NOT NULL,
                    sha256 TEXT NOT NULL,
                    n_chunks INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    doc_type TEXT NOT NULL DEFAULT '',
                    source TEXT NOT NULL DEFAULT '',
                    tenant TEXT NOT NULL DEFAULT 'default',
                    tags TEXT NOT NULL DEFAULT ''
                );
                CREATE TABLE IF NOT EXISTS chunks(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id INTEGER NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                    chunk_idx INTEGER NOT NULL,
                    page INTEGER,
                    text TEXT NOT NULL,
                    embedding BLOB NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
                """
            )
            # Lightweight migration for older DBs missing metadata columns
            cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(documents)").fetchall()}
            for col, ddl in (
                ("doc_type", "TEXT NOT NULL DEFAULT ''"),
                ("source", "TEXT NOT NULL DEFAULT ''"),
                ("tenant", "TEXT NOT NULL DEFAULT 'default'"),
                ("tags", "TEXT NOT NULL DEFAULT ''"),
            ):
                if col not in cols:
                    self.conn.execute(f"ALTER TABLE documents ADD COLUMN {col} {ddl}")
            self.conn.commit()

            row = self.conn.execute("SELECT value FROM meta WHERE key='dim'").fetchone()
            if row is None:
                self.conn.execute("INSERT INTO meta VALUES('dim', ?)", (str(self.dim),))
                self.conn.commit()
            elif int(row["value"]) != self.dim:
                raise ValueError(
                    f"Existing index was built with EMBED_DIM={row['value']} but the current setting is "
                    f"{self.dim}. Set EMBED_DIM={row['value']} or delete the '{self.dir}' folder and re-ingest."
                )

    def _new_index(self) -> faiss.Index:
        return faiss.IndexIDMap2(faiss.IndexFlatIP(self.dim))

    def _count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

    def _load_or_rebuild(self) -> faiss.Index:
        if self.index_path.exists():
            try:
                idx = faiss.read_index(str(self.index_path))
                if idx.d == self.dim and idx.ntotal == self._count():
                    return idx
            except Exception:
                pass
        return self.rebuild_index()

    def rebuild_index(self) -> faiss.Index:
        with self.lock:
            idx = self._new_index()
            rows = self.conn.execute("SELECT id, embedding FROM chunks ORDER BY id").fetchall()
            if rows:
                ids = np.asarray([r["id"] for r in rows], dtype=np.int64)
                vecs = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
                idx.add_with_ids(np.ascontiguousarray(vecs), ids)
            self.index = idx
            self._save()
            return idx

    def _save(self) -> None:
        tmp = self.index_path.with_suffix(".tmp")
        faiss.write_index(self.index, str(tmp))
        os.replace(tmp, self.index_path)

    def reload(self) -> None:
        with self.lock:
            self.index = self._load_or_rebuild()

    def close(self) -> None:
        with self.lock:
            self.conn.close()

    # ------------------------------------------------------------------ writes
    def add_document(
        self,
        name: str,
        sha256: str,
        pieces: list[dict],
        embeddings: np.ndarray,
        *,
        doc_type: Optional[str] = None,
        source: Optional[str] = None,
        tenant: str = "default",
        tags: Optional[list[str]] = None,
    ) -> int:
        assert len(pieces) == len(embeddings)
        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        inferred_type = (doc_type or Path(name).suffix.lstrip(".")).lower()
        source_val = source or name
        tags_val = ",".join(t.strip().lower() for t in (tags or []) if t.strip())
        with self.lock:
            self.delete_document(name)
            cur = self.conn.cursor()
            cur.execute(
                """INSERT INTO documents(name, sha256, n_chunks, created_at, doc_type, source, tenant, tags)
                   VALUES(?,?,?,?,?,?,?,?)""",
                (
                    name,
                    sha256,
                    len(pieces),
                    datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    inferred_type,
                    source_val,
                    tenant,
                    tags_val,
                ),
            )
            doc_id = cur.lastrowid
            ids = []
            for p, emb in zip(pieces, embeddings):
                cur.execute(
                    "INSERT INTO chunks(doc_id, chunk_idx, page, text, embedding) VALUES(?,?,?,?,?)",
                    (doc_id, p["chunk_idx"], p.get("page"), p["text"], emb.tobytes()),
                )
                ids.append(cur.lastrowid)
            self.conn.commit()
            self.index.add_with_ids(embeddings, np.asarray(ids, dtype=np.int64))
            self._save()
            return doc_id

    def delete_document(self, name: str) -> bool:
        with self.lock:
            row = self.conn.execute("SELECT doc_id FROM documents WHERE name=?", (name,)).fetchone()
            if row is None:
                return False
            ids = [r[0] for r in self.conn.execute("SELECT id FROM chunks WHERE doc_id=?", (row["doc_id"],))]
            if ids:
                self.index.remove_ids(np.asarray(ids, dtype=np.int64))
            self.conn.execute("DELETE FROM documents WHERE doc_id=?", (row["doc_id"],))
            self.conn.commit()
            self._save()
            return True

    # ------------------------------------------------------------------ reads & filtering
    def filter_chunk_ids(self, flt: Optional[MetadataFilter]) -> Optional[set[int]]:
        """Return matching chunk IDs for `flt`, or None if no filters are active."""
        if flt is None or not flt.is_active():
            return None

        clauses: list[str] = []
        params: list[object] = []

        if flt.doc_names:
            q = ",".join("?" * len(flt.doc_names))
            clauses.append(f"d.name IN ({q})")
            params.extend(flt.doc_names)
        if flt.doc_types:
            types = [t.lstrip(".").lower() for t in flt.doc_types]
            q = ",".join("?" * len(types))
            clauses.append(f"LOWER(d.doc_type) IN ({q})")
            params.extend(types)
        if flt.tenant:
            clauses.append("d.tenant = ?")
            params.append(flt.tenant)
        if flt.source:
            clauses.append("d.source LIKE ?")
            params.append(f"%{flt.source}%")
        if flt.date_from:
            clauses.append("substr(d.created_at, 1, 10) >= ?")
            params.append(flt.date_from[:10])
        if flt.date_to:
            clauses.append("substr(d.created_at, 1, 10) <= ?")
            params.append(flt.date_to[:10])
        if flt.page_min is not None:
            clauses.append("(c.page IS NOT NULL AND c.page >= ?)")
            params.append(flt.page_min)
        if flt.page_max is not None:
            clauses.append("(c.page IS NOT NULL AND c.page <= ?)")
            params.append(flt.page_max)
        for tag in flt.tags:
            clauses.append("(',' || LOWER(d.tags) || ',') LIKE ?")
            params.append(f"%,{tag.strip().lower()},%")

        where = " AND ".join(clauses) if clauses else "1=1"
        with self.lock:
            rows = self.conn.execute(
                f"SELECT c.id FROM chunks c JOIN documents d ON d.doc_id = c.doc_id WHERE {where}",
                params,
            ).fetchall()
        return {int(r["id"]) for r in rows}

    def search(self, qvec: np.ndarray, k: int) -> list[tuple[int, float]]:
        with self.lock:
            if self.index.ntotal == 0:
                return []
            q = np.ascontiguousarray(qvec.reshape(1, -1), dtype=np.float32)
            scores, ids = self.index.search(q, min(k, self.index.ntotal))
            return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]

    def get_chunks(self, ids: list[int]) -> dict[int, Chunk]:
        if not ids:
            return {}
        with self.lock:
            q = ",".join("?" * len(ids))
            rows = self.conn.execute(
                f"""SELECT c.id, c.doc_id, d.name, c.chunk_idx, c.page, c.text,
                           d.doc_type, d.source, d.tenant, d.tags, d.created_at
                    FROM chunks c JOIN documents d ON d.doc_id = c.doc_id WHERE c.id IN ({q})""",
                ids,
            ).fetchall()
        return {
            r["id"]: Chunk(
                id=r["id"],
                doc_id=r["doc_id"],
                doc_name=r["name"],
                chunk_idx=r["chunk_idx"],
                page=r["page"],
                text=r["text"],
                doc_type=r["doc_type"],
                source=r["source"],
                tenant=r["tenant"],
                tags=r["tags"],
                created_at=r["created_at"],
            )
            for r in rows
        }

    def all_texts(self) -> list[tuple[int, str]]:
        with self.lock:
            return [(r["id"], r["text"]) for r in self.conn.execute("SELECT id, text FROM chunks ORDER BY id")]

    def signature(self) -> tuple[int, int]:
        with self.lock:
            r = self.conn.execute("SELECT COUNT(*), COALESCE(MAX(id), 0) FROM chunks").fetchone()
            return int(r[0]), int(r[1])

    def get_document(self, name: str) -> Optional[dict]:
        with self.lock:
            r = self.conn.execute("SELECT * FROM documents WHERE name=?", (name,)).fetchone()
            return dict(r) if r else None

    def list_documents(self) -> list[dict]:
        with self.lock:
            return [dict(r) for r in self.conn.execute("SELECT * FROM documents ORDER BY created_at DESC")]

    def stats(self) -> dict:
        with self.lock:
            n_docs = self.conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            return {"documents": n_docs, "chunks": self._count(), "vectors": int(self.index.ntotal), "dim": self.dim}
