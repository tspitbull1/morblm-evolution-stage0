"""
Evidence-Preserving Document Index for MorbLM v2.0.

Combines:
  - SQLite FTS5 (`unicode61`) full-text search
  - Ukrainian inflection stemming (`morblm.ukrainian.nlp.normalize_for_search`)
  - Optional dense vector cosine reranking via pluggable embedder + RRF fusion
  - Exact chunk-level provenance (`file`, `page`, `chunk_idx`, `sha256`, `quote`)
  - Honest abstention (`"ABSTAIN: NOT_FOUND_IN_DOCUMENTS"`) when evidence is absent
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from morblm.documents.reader import DocumentContent, DocumentReader
from morblm.ukrainian.editor import UkrainianTextEditor
from morblm.ukrainian.nlp import (
    _EN_STOPWORDS,
    _UK_STOPWORDS,
    normalize_for_search,
    normalize_ukrainian,
)

ABSTAIN_NOT_FOUND = "ABSTAIN: NOT_FOUND_IN_DOCUMENTS"


@dataclass
class SearchHit:
    """Single retrieved evidence chunk with exact document provenance."""

    file: str
    page: int
    chunk_idx: int
    sha256: str
    quote: str
    score: float
    section_title: str = ""
    bm25_score: float = 0.0
    dense_score: float | None = None
    citation: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "file": self.file,
            "page": self.page,
            "chunk_idx": self.chunk_idx,
            "sha256": self.sha256,
            "quote": self.quote,
            "score": self.score,
            "section_title": self.section_title,
            "bm25_score": self.bm25_score,
            "dense_score": self.dense_score,
            "citation": self.citation,
        }

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def keys(self):
        return (
            "file", "page", "chunk_idx", "sha256", "quote",
            "score", "section_title", "bm25_score", "dense_score", "citation",
        )


def _chunk_text(text: str, chunk_size: int = 600, chunk_overlap: int = 100) -> list[str]:
    """Split text into overlapping chunks respecting paragraph/sentence boundaries."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    n = len(cleaned)
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            # Prefer splitting on paragraph, newline, or sentence end inside final 35% of window
            min_cut = start + int(chunk_size * 0.65)
            cut = -1
            for sep in ("\n\n", "\n", ". ", "! ", "? ", "; ", " "):
                pos = cleaned.rfind(sep, min_cut, end)
                if pos != -1:
                    cut = pos + len(sep)
                    break
            if cut > start:
                end = cut

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start = max(start + 1, end - chunk_overlap)
    return chunks


def _sanitize_fts_tokens(text: str) -> list[str]:
    """Extract safe alphanumeric/Cyrillic tokens for SQLite FTS5 MATCH queries."""
    tokens = re.findall(r"[0-9A-Za-zА-Яа-яЄєІіЇїҐґЁё_]+", text.lower())
    seen: set[str] = set()
    out: list[str] = []
    for t in tokens:
        if len(t) >= 2 and t not in seen:
            seen.add(t)
            out.append(t)
    return out


class DocumentEvidenceIndex:
    """
    SQLite FTS5 + Ukrainian stemmer + optional dense vector RRF document evidence index.
    """

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        reader: DocumentReader | None = None,
        embedder: Callable[[list[str]], Any] | None = None,
        chunk_size: int = 600,
        chunk_overlap: int = 100,
        rrf_k: int = 60,
    ) -> None:
        self.db_path = str(db_path)
        self.reader = reader or DocumentReader()
        self.embedder = embedder
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.rrf_k = rrf_k

        if self.db_path != ":memory:":
            Path(self.db_path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        cur = self._conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                doc_id INTEGER PRIMARY KEY AUTOINCREMENT,
                path TEXT UNIQUE NOT NULL,
                filename TEXT NOT NULL,
                format TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                word_count INTEGER NOT NULL,
                char_count INTEGER NOT NULL,
                metadata_json TEXT NOT NULL,
                indexed_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id INTEGER NOT NULL,
                file TEXT NOT NULL,
                page INTEGER NOT NULL,
                chunk_idx INTEGER NOT NULL,
                sha256 TEXT NOT NULL,
                section_title TEXT NOT NULL DEFAULT '',
                quote TEXT NOT NULL,
                stemmed TEXT NOT NULL,
                embedding BLOB,
                FOREIGN KEY(doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);
            CREATE INDEX IF NOT EXISTS idx_chunks_file ON chunks(file);

            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                quote,
                stemmed,
                content='chunks',
                content_rowid='chunk_id',
                tokenize='unicode61 remove_diacritics 0'
            );

            CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
                INSERT INTO chunks_fts(rowid, quote, stemmed)
                VALUES (new.chunk_id, new.quote, new.stemmed);
            END;

            CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
                INSERT INTO chunks_fts(chunks_fts, rowid, quote, stemmed)
                VALUES ('delete', old.chunk_id, old.quote, old.stemmed);
            END;
            """
        )
        self._conn.commit()

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None  # type: ignore

    def __enter__(self) -> DocumentEvidenceIndex:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _embed_batch(self, texts: list[str]) -> list[bytes | None]:
        if self.embedder is None or not texts:
            return [None] * len(texts)
        arr = np.asarray(self.embedder(texts), dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        # Unit-normalize for fast cosine dot product
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        arr = arr / norms
        return [arr[i].astype(np.float32).tobytes() for i in range(arr.shape[0])]

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------

    def index_document(self, doc: DocumentContent, *, force: bool = False) -> dict[str, Any]:
        """Index an already-parsed `DocumentContent` object."""
        cur = self._conn.cursor()
        existing = cur.execute(
            "SELECT doc_id, sha256 FROM documents WHERE path = ?",
            (doc.path,),
        ).fetchone()

        if existing is not None:
            if existing["sha256"] == doc.sha256 and not force:
                return {
                    "file": doc.path,
                    "status": "unchanged",
                    "sha256": doc.sha256,
                    "chunks_indexed": 0,
                }
            # Remove old chunks (trigger cleans FTS5) and document row
            cur.execute("DELETE FROM chunks WHERE doc_id = ?", (existing["doc_id"],))
            cur.execute("DELETE FROM documents WHERE doc_id = ?", (existing["doc_id"],))

        now_iso = datetime.now(timezone.utc).isoformat()
        cur.execute(
            """
            INSERT INTO documents (path, filename, format, sha256, word_count, char_count, metadata_json, indexed_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                doc.path,
                Path(doc.path).name,
                doc.format,
                doc.sha256,
                doc.word_count,
                doc.char_count,
                json.dumps(doc.metadata, ensure_ascii=False),
                now_iso,
            ),
        )
        doc_id = cur.lastrowid

        chunk_records: list[tuple[int, int, str, str, str]] = []
        for page in doc.pages:
            page_chunks = _chunk_text(
                page.text,
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )
            for c_idx, quote in enumerate(page_chunks):
                stemmed = normalize_for_search(quote)
                chunk_records.append((page.page_num, c_idx, page.title, quote, stemmed))

        embeddings = self._embed_batch([r[3] for r in chunk_records])

        for (page_num, c_idx, sec_title, quote, stemmed), emb_blob in zip(
            chunk_records, embeddings
        ):
            cur.execute(
                """
                INSERT INTO chunks (doc_id, file, page, chunk_idx, sha256, section_title, quote, stemmed, embedding)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc_id,
                    doc.path,
                    page_num,
                    c_idx,
                    doc.sha256,
                    sec_title,
                    quote,
                    stemmed,
                    emb_blob,
                ),
            )

        self._conn.commit()
        return {
            "file": doc.path,
            "status": "indexed",
            "sha256": doc.sha256,
            "chunks_indexed": len(chunk_records),
        }

    def index_file(self, path: str | Path, *, force: bool = False) -> dict[str, Any]:
        """Read and index a single file."""
        doc = self.reader.read(path)
        return self.index_document(doc, force=force)

    def index_directory(
        self,
        dir_path: str | Path,
        *,
        recursive: bool = True,
        extensions: set[str] | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """Index all supported documents in a directory."""
        root = Path(dir_path).expanduser().resolve()
        if not root.exists() or not root.is_dir():
            raise NotADirectoryError(f"Directory not found: {root}")

        allowed = {e.lower() for e in (extensions or self.reader.SUPPORTED_EXTENSIONS)}
        iterator = root.rglob("*") if recursive else root.glob("*")

        indexed: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []
        total_chunks = 0

        for p in sorted(iterator):
            if not p.is_file() or p.suffix.lower() not in allowed:
                continue
            try:
                res = self.index_file(p, force=force)
                indexed.append(res)
                total_chunks += int(res.get("chunks_indexed", 0))
            except Exception as exc:
                errors.append({"file": str(p), "error": str(exc)})

        return {
            "directory": str(root),
            "files_processed": len(indexed),
            "total_chunks_indexed": total_chunks,
            "errors": errors,
            "results": indexed,
        }

    def remove_file(self, path: str | Path) -> bool:
        """Remove a document and all of its chunks from the index."""
        resolved = str(Path(path).expanduser().resolve())
        cur = self._conn.cursor()
        row = cur.execute("SELECT doc_id FROM documents WHERE path = ?", (resolved,)).fetchone()
        if row is None:
            return False
        cur.execute("DELETE FROM chunks WHERE doc_id = ?", (row["doc_id"],))
        cur.execute("DELETE FROM documents WHERE doc_id = ?", (row["doc_id"],))
        self._conn.commit()
        return True

    def stats(self) -> dict[str, Any]:
        """Return counts of indexed documents and chunks."""
        cur = self._conn.cursor()
        n_docs = cur.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        n_chunks = cur.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        n_emb = cur.execute("SELECT COUNT(*) FROM chunks WHERE embedding IS NOT NULL").fetchone()[0]
        return {
            "db_path": self.db_path,
            "documents": n_docs,
            "chunks": n_chunks,
            "embedded_chunks": n_emb,
        }

    # ------------------------------------------------------------------
    # Search & RRF Fusion
    # ------------------------------------------------------------------

    def _fts_candidates(
        self,
        tokens: list[str],
        limit: int,
        file_filter: str | None = None,
    ) -> list[tuple[int, float]]:
        """Query FTS5 with safe quoted tokens; try AND first, then OR."""
        if not tokens:
            return []

        cur = self._conn.cursor()
        where_extra = " AND c.file LIKE ?" if file_filter else ""
        params_extra = [f"%{file_filter}%"] if file_filter else []

        results: dict[int, float] = {}
        # 1. Strict AND query (best precision)
        if len(tokens) > 1:
            and_expr = " AND ".join(f'"{t}"' for t in tokens[:12])
            try:
                rows = cur.execute(
                    f"""
                    SELECT c.chunk_id, bm25(chunks_fts) AS rank
                    FROM chunks_fts
                    JOIN chunks c ON c.chunk_id = chunks_fts.rowid
                    WHERE chunks_fts MATCH ?{where_extra}
                    ORDER BY rank
                    LIMIT ?
                    """,
                    [and_expr, *params_extra, limit],
                ).fetchall()
                for r in rows:
                    results[int(r["chunk_id"])] = float(-r["rank"])
            except sqlite3.OperationalError:
                pass

        # 2. OR query (broader recall, especially across Ukrainian inflections)
        if len(results) < limit:
            or_expr = " OR ".join(f'"{t}"' for t in tokens[:20])
            try:
                rows = cur.execute(
                    f"""
                    SELECT c.chunk_id, bm25(chunks_fts) AS rank
                    FROM chunks_fts
                    JOIN chunks c ON c.chunk_id = chunks_fts.rowid
                    WHERE chunks_fts MATCH ?{where_extra}
                    ORDER BY rank
                    LIMIT ?
                    """,
                    [or_expr, *params_extra, limit],
                ).fetchall()
                for r in rows:
                    cid = int(r["chunk_id"])
                    score = float(-r["rank"])
                    if cid not in results or score > results[cid]:
                        results[cid] = score
            except sqlite3.OperationalError:
                pass

        return sorted(results.items(), key=lambda kv: kv[1], reverse=True)

    def _dense_candidates(
        self,
        query: str,
        limit: int,
        file_filter: str | None = None,
    ) -> list[tuple[int, float]]:
        """Compute cosine similarity against stored chunk embeddings."""
        if self.embedder is None:
            return []
        q_arr = np.asarray(self.embedder([query]), dtype=np.float32).reshape(-1)
        q_norm = float(np.linalg.norm(q_arr))
        if q_norm <= 1e-12:
            return []
        q_vec = q_arr / q_norm

        cur = self._conn.cursor()
        if file_filter:
            rows = cur.execute(
                "SELECT chunk_id, embedding FROM chunks WHERE embedding IS NOT NULL AND file LIKE ?",
                (f"%{file_filter}%",),
            ).fetchall()
        else:
            rows = cur.execute(
                "SELECT chunk_id, embedding FROM chunks WHERE embedding IS NOT NULL"
            ).fetchall()

        scored: list[tuple[int, float]] = []
        for r in rows:
            vec = np.frombuffer(r["embedding"], dtype=np.float32)
            if vec.shape == q_vec.shape:
                sim = float(np.dot(q_vec, vec))
                scored.append((int(r["chunk_id"]), sim))
        scored.sort(key=lambda kv: kv[1], reverse=True)
        return scored[:limit]

    def search(
        self,
        query: str,
        top_k: int = 5,
        *,
        min_score: float = 0.0,
        file_filter: str | None = None,
    ) -> list[SearchHit]:
        """
        Hybrid FTS5 (raw + Ukrainian stemmed) + optional dense cosine RRF search.

        Returns list of `SearchHit` objects with exact provenance
        (`file`, `page`, `chunk_idx`, `sha256`, `quote`, `citation`).
        """
        if not query or not query.strip() or top_k <= 0:
            return []

        norm_q = normalize_ukrainian(query)
        stemmed_q = normalize_for_search(norm_q)
        # Filter stopwords for sharper FTS5 ranking while keeping content tokens
        stop = _UK_STOPWORDS | _EN_STOPWORDS
        raw_tokens = _sanitize_fts_tokens(norm_q)
        stem_tokens = _sanitize_fts_tokens(stemmed_q)
        content_tokens = [t for t in dict.fromkeys(stem_tokens + raw_tokens) if t not in stop]
        query_tokens = content_tokens if content_tokens else list(dict.fromkeys(stem_tokens + raw_tokens))

        pool_k = max(top_k * 4, 20)
        fts_ranked = self._fts_candidates(query_tokens, limit=pool_k, file_filter=file_filter)
        dense_ranked = self._dense_candidates(norm_q, limit=pool_k, file_filter=file_filter)

        if not fts_ranked and not dense_ranked:
            return []

        bm25_map = dict(fts_ranked)
        dense_map = dict(dense_ranked)

        # Reciprocal Rank Fusion when dense embeddings exist, otherwise normalized BM25/RRF
        combined_scores: dict[int, float] = {}
        if dense_ranked:
            for rank, (cid, _) in enumerate(fts_ranked, start=1):
                combined_scores[cid] = combined_scores.get(cid, 0.0) + 1.0 / (self.rrf_k + rank)
            for rank, (cid, _) in enumerate(dense_ranked, start=1):
                combined_scores[cid] = combined_scores.get(cid, 0.0) + 1.0 / (self.rrf_k + rank)
        else:
            for cid, bm25_s in fts_ranked:
                combined_scores[cid] = bm25_s

        ordered_cids = sorted(
            combined_scores.keys(),
            key=lambda cid: combined_scores[cid],
            reverse=True,
        )[:top_k]

        cur = self._conn.cursor()
        placeholders = ",".join("?" for _ in ordered_cids)
        rows = cur.execute(
            f"""
            SELECT chunk_id, file, page, chunk_idx, sha256, section_title, quote
            FROM chunks
            WHERE chunk_id IN ({placeholders})
            """,
            ordered_cids,
        ).fetchall()
        row_map = {int(r["chunk_id"]): r for r in rows}

        hits: list[SearchHit] = []
        for cid in ordered_cids:
            score = round(combined_scores[cid], 6)
            if score < min_score:
                continue
            r = row_map.get(cid)
            if r is None:
                continue
            fname = Path(r["file"]).name
            short_sha = r["sha256"][:8]
            citation = f"[{fname} p.{r['page']} #{r['chunk_idx']} sha256:{short_sha}]"
            hits.append(
                SearchHit(
                    file=r["file"],
                    page=int(r["page"]),
                    chunk_idx=int(r["chunk_idx"]),
                    sha256=r["sha256"],
                    quote=r["quote"],
                    score=score,
                    section_title=r["section_title"],
                    bm25_score=round(bm25_map.get(cid, 0.0), 6),
                    dense_score=round(dense_map[cid], 6) if cid in dense_map else None,
                    citation=citation,
                )
            )
        return hits

    # ------------------------------------------------------------------
    # Grounded Answering with Abstention
    # ------------------------------------------------------------------

    def answer(
        self,
        query: str,
        *,
        top_k: int = 5,
        min_coverage: float = 0.25,
    ) -> dict[str, Any]:
        """
        Return grounded evidence snippets with citations, or strictly abstain
        (`"ABSTAIN: NOT_FOUND_IN_DOCUMENTS"`) when the indexed documents do not
        contain supporting evidence for the query.
        """
        hits = self.search(query, top_k=top_k)
        if not hits:
            return {
                "query": query,
                "answer": ABSTAIN_NOT_FOUND,
                "abstained": True,
                "confidence": 0.0,
                "citations": [],
                "hits": [],
            }

        # Verify lexical/semantic support coverage before answering
        stop = _UK_STOPWORDS | _EN_STOPWORDS
        q_stems = [
            t for t in _sanitize_fts_tokens(normalize_for_search(query)) if t not in stop
        ]
        if not q_stems:
            q_stems = _sanitize_fts_tokens(normalize_ukrainian(query))

        best_coverage = 0.0
        supported_hits: list[tuple[SearchHit, float]] = []
        for hit in hits:
            hit_stems = set(_sanitize_fts_tokens(normalize_for_search(hit.quote)))
            hit_raw = set(_sanitize_fts_tokens(hit.quote))
            vocab = hit_stems | hit_raw
            matched = sum(1 for t in q_stems if t in vocab)
            cov = matched / max(1, len(q_stems))
            # Dense similarity may boost partial lexical evidence, but never fabricate
            # support when zero query content tokens appear in the chunk.
            if matched >= 1 and hit.dense_score is not None and hit.dense_score >= 0.65:
                cov = max(cov, min(1.0, cov + 0.25 * float(hit.dense_score)))
            if cov > best_coverage:
                best_coverage = cov
            if matched >= 1 and cov >= min_coverage:
                supported_hits.append((hit, cov))

        if not supported_hits or best_coverage < min_coverage:
            return {
                "query": query,
                "answer": ABSTAIN_NOT_FOUND,
                "abstained": True,
                "confidence": round(best_coverage, 4),
                "citations": [],
                "hits": [h.to_dict() for h in hits],
            }

        # Extract the most query-relevant sentence(s) from the top supported hits
        selected_snippets: list[str] = []
        citations: list[dict[str, Any]] = []
        seen_quotes: set[str] = set()

        for hit, _cov in supported_hits[:3]:
            sents = UkrainianTextEditor.split_sentences(hit.quote) or [hit.quote]
            best_sent = max(
                sents,
                key=lambda s: sum(
                    1
                    for t in q_stems
                    if t in set(_sanitize_fts_tokens(normalize_for_search(s)))
                    or t in set(_sanitize_fts_tokens(s))
                ),
            )
            snippet = best_sent.strip()
            if snippet and snippet not in seen_quotes:
                seen_quotes.add(snippet)
                selected_snippets.append(f"{snippet} {hit.citation}")
                citations.append({
                    "citation": hit.citation,
                    "file": hit.file,
                    "page": hit.page,
                    "chunk_idx": hit.chunk_idx,
                    "sha256": hit.sha256,
                    "quote": hit.quote,
                })

        if not selected_snippets:
            return {
                "query": query,
                "answer": ABSTAIN_NOT_FOUND,
                "abstained": True,
                "confidence": 0.0,
                "citations": [],
                "hits": [],
            }

        return {
            "query": query,
            "answer": "\n".join(selected_snippets),
            "abstained": False,
            "confidence": round(min(1.0, best_coverage), 4),
            "citations": citations,
            "hits": [h.to_dict() for h, _ in supported_hits],
        }


__all__ = ["ABSTAIN_NOT_FOUND", "SearchHit", "DocumentEvidenceIndex"]
