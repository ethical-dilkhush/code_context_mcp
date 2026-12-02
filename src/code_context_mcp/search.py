"""Semantic, keyword and hybrid search over indexed chunks.

* semantic: cosine similarity between the query embedding and every chunk
  vector (an in-memory float32 matrix, reloaded when the index changes);
* keyword: SQLite FTS5 BM25 over names, signatures, docstrings, code,
  identifier sub-words and paths, with per-column weights;
* hybrid: Reciprocal Rank Fusion of both rankings, plus a boost when the query
  names a symbol exactly and a small discount for glue code between symbols.
"""

from __future__ import annotations

import fnmatch
import json
import threading
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np

from .embeddings import EmbedderHandle
from .errors import CodeContextError, EmbeddingError
from .store import Store
from .textutil import STOPWORDS, query_terms, split_identifier, truncate, words

RRF_K = 60
CANDIDATES = 100
EXACT_NAME_BONUS = 0.6 / RRF_K
PARTIAL_NAME_BONUS = 0.3 / RRF_K
KIND_WEIGHT = {"module": 0.8, "block": 0.85, "section": 0.9}
MODES = ("hybrid", "semantic", "keyword")


@dataclass
class Filters:
    language: str | None = None
    kind: str | None = None
    path: str | None = None  # glob (``src/**/*.py``) or substring (``src/api``)

    @property
    def active(self) -> bool:
        return bool(self.language or self.kind or self.path)

    def match_path(self, path: str) -> bool:
        if not self.path:
            return True
        pattern = self.path.strip()
        if any(ch in pattern for ch in "*?["):
            return fnmatch.fnmatch(path, pattern) or fnmatch.fnmatch(path, pattern.rstrip("/") + "/*")
        return pattern.strip("/") in path

    def match(self, row) -> bool:
        if self.language and row["language"].lower() != self.language.lower():
            return False
        if self.kind and row["kind"].lower() != self.kind.lower():
            return False
        return self.match_path(row["path"])


@dataclass
class Hit:
    chunk_id: int
    score: float = 0.0
    semantic_rank: int | None = None
    semantic_score: float | None = None
    keyword_rank: int | None = None
    keyword_score: float | None = None
    name_match: str | None = None  # exact | partial

    @property
    def matched_by(self) -> list[str]:
        out = []
        if self.semantic_rank is not None:
            out.append("semantic")
        if self.keyword_rank is not None:
            out.append("keyword")
        if self.name_match:
            out.append(f"{self.name_match}_name")
        return out


@dataclass
class SearchOutcome:
    hits: list[Hit]
    rows: dict[int, Any]
    mode: str
    embedder: str | None
    warnings: list[str] = field(default_factory=list)


def fts_match_expression(query: str) -> str:
    """An FTS5 MATCH string: every meaningful term (and identifier sub-word) OR-ed, longer ones as prefixes."""
    parts = []
    for term in query_terms(query):
        escaped = term.replace('"', '""')
        parts.append(f'"{escaped}"*' if len(term) >= 4 else f'"{escaped}"')
    return " OR ".join(parts)


def _top_k(scores: np.ndarray, k: int) -> np.ndarray:
    if scores.size == 0:
        return np.zeros(0, dtype=np.int64)
    k = min(k, scores.size)
    part = np.argpartition(-scores, k - 1)[:k]
    return part[np.argsort(-scores[part])]


class SearchEngine:
    def __init__(self, store: Store, embedders: EmbedderHandle) -> None:
        self.store = store
        self.embedders = embedders
        self._lock = threading.Lock()
        self._cache_key: tuple[int, str] | None = None
        self._ids = np.zeros(0, dtype=np.int64)
        self._matrix = np.zeros((0, 0), dtype=np.float32)

    # ------------------------------------------------------------------ rankings

    def _vectors(self, model: str) -> tuple[np.ndarray, np.ndarray]:
        key = (self.store.generation(), model)
        with self._lock:
            if key != self._cache_key:
                self._ids, self._matrix = self.store.load_vectors(model)
                self._cache_key = key
            return self._ids, self._matrix

    def _allowed_ids(self, filters: Filters) -> set[int] | None:
        if not filters.active:
            return None
        clauses, params = [], []
        if filters.language:
            clauses.append("language = ? COLLATE NOCASE")
            params.append(filters.language)
        if filters.kind:
            clauses.append("kind = ? COLLATE NOCASE")
            params.append(filters.kind)
        where = " AND ".join(clauses) or "1"
        rows = self.store.query(f"SELECT id, path FROM chunks WHERE {where}", params)
        return {r["id"] for r in rows if filters.match_path(r["path"])}

    def semantic(self, query: str, limit: int, allowed: set[int] | None = None) -> tuple[list[tuple[int, float]], str]:
        embedder = self.embedders.get()
        ids, matrix = self._vectors(embedder.name)
        if ids.size == 0:
            return [], embedder.name
        query_vec = embedder.embed_query(query)
        if query_vec.shape[0] != matrix.shape[1]:
            raise EmbeddingError("Stored embeddings have a different dimension than the current model; re-index.")
        scores = matrix @ query_vec
        if allowed is not None:
            mask = np.fromiter((i in allowed for i in ids), dtype=bool, count=ids.size)
            scores = np.where(mask, scores, -np.inf)
        order = _top_k(scores, limit)
        return [(int(ids[i]), float(scores[i])) for i in order if np.isfinite(scores[i])], embedder.name

    def keyword(self, query: str, limit: int, allowed: set[int] | None = None) -> list[tuple[int, float]]:
        match = fts_match_expression(query)
        if not match:
            return []
        fetch = limit if allowed is None else max(limit * 10, 500)
        results = self.store.fts_search(match, fetch)
        if allowed is not None:
            results = [r for r in results if r[0] in allowed]
        return results[:limit]

    # ------------------------------------------------------------------ public

    def search(self, query: str, *, mode: str = "hybrid", limit: int = 10, filters: Filters | None = None) -> SearchOutcome:
        query = (query or "").strip()
        if not query:
            raise CodeContextError("The search query is empty.")
        mode = (mode or "hybrid").lower()
        if mode not in MODES:
            raise CodeContextError(f"Unknown search mode {mode!r}; use one of: {', '.join(MODES)}")
        limit = max(1, min(int(limit), 50))
        filters = filters or Filters()
        allowed = self._allowed_ids(filters)
        warnings: list[str] = []
        pool = max(CANDIDATES, limit * 3)

        semantic: list[tuple[int, float]] = []
        embedder_name: str | None = None
        if mode in ("hybrid", "semantic"):
            try:
                semantic, embedder_name = self.semantic(query, pool, allowed)
            except EmbeddingError as exc:
                if mode == "semantic":
                    raise
                warnings.append(f"Semantic search unavailable, showing keyword results only: {exc}")
            if embedder_name and embedder_name.startswith("hash:"):
                warnings.append("Semantic ranking uses the lexical hash embedder (no neural model loaded).")
        keyword = self.keyword(query, pool, allowed) if mode in ("hybrid", "keyword") else []

        hits: dict[int, Hit] = {}
        for rank, (chunk_id, score) in enumerate(semantic, 1):
            hit = hits.setdefault(chunk_id, Hit(chunk_id))
            hit.semantic_rank, hit.semantic_score = rank, round(score, 4)
        for rank, (chunk_id, score) in enumerate(keyword, 1):
            hit = hits.setdefault(chunk_id, Hit(chunk_id))
            hit.keyword_rank, hit.keyword_score = rank, round(score, 4)

        rows = self.store.chunks_by_ids(list(hits))
        meaningful = {w.lower() for w in words(query) if w.lower() not in STOPWORDS}
        identifier_like = len(meaningful) <= 2
        query_parts = {p for w in words(query) for p in (split_identifier(w) or [w.lower()])}
        compact = query.replace(" ", "").lower()
        for hit in hits.values():
            row = rows.get(hit.chunk_id)
            if row is None:
                continue
            name = row["name"].lower()
            if name == compact or row["qualified_name"].lower() == compact or (identifier_like and name in meaningful):
                hit.name_match = "exact"
            else:
                parts = split_identifier(row["name"])
                if len(parts) >= 2 and set(parts) <= query_parts:
                    hit.name_match = "partial"
            if mode == "semantic":
                hit.score = hit.semantic_score or 0.0
            elif mode == "keyword":
                hit.score = hit.keyword_score or 0.0
            else:
                score = 0.0
                if hit.semantic_rank is not None:
                    score += 1.0 / (RRF_K + hit.semantic_rank)
                if hit.keyword_rank is not None:
                    score += 1.0 / (RRF_K + hit.keyword_rank)
                if hit.name_match == "exact":
                    score += EXACT_NAME_BONUS
                elif hit.name_match == "partial":
                    score += PARTIAL_NAME_BONUS
                hit.score = score * KIND_WEIGHT.get(row["kind"], 1.0)

        ranked = sorted((h for h in hits.values() if h.chunk_id in rows), key=lambda h: -h.score)[:limit]
        return SearchOutcome(hits=ranked, rows=rows, mode=mode, embedder=embedder_name, warnings=warnings)

    # ------------------------------------------------------------------ notes

    def search_notes(self, query: str, limit: int = 5) -> list[tuple[int, float]]:
        match = fts_match_expression(query)
        keyword = self.store.notes_fts_search(match, 50) if match else []
        semantic: list[tuple[int, float]] = []
        try:
            embedder = self.embedders.get()
            vectors = self.store.note_vectors(embedder.name)
            if vectors:
                q = embedder.embed_query(query)
                scored = sorted(((nid, float(vec @ q)) for nid, vec in vectors), key=lambda x: -x[1])
                # Only notes that are actually about the query, not merely the nearest ones.
                threshold = 0.25 if embedder.name.startswith("hash:") else 0.55
                semantic = [s for s in scored if s[1] >= threshold][:50]
        except EmbeddingError:
            pass
        fused: dict[int, float] = {}
        for ranking in (semantic, keyword):
            for rank, (note_id, _) in enumerate(ranking, 1):
                fused[note_id] = fused.get(note_id, 0.0) + 1.0 / (RRF_K + rank)
        return sorted(fused.items(), key=lambda x: -x[1])[:limit]


def chunk_view(row, *, preview_lines: int | None = 12, include_content: bool = False) -> dict[str, Any]:
    """The JSON shape used for a chunk everywhere in the API."""
    view: dict[str, Any] = {
        "chunk_id": row["uid"],
        "path": row["path"],
        "start_line": row["start_line"],
        "end_line": row["end_line"],
        "location": f"{row['path']}:{row['start_line']}-{row['end_line']}",
        "language": row["language"],
        "kind": row["kind"],
        "name": row["name"],
        "qualified_name": row["qualified_name"],
    }
    if row["signature"]:
        view["signature"] = row["signature"]
    if row["docstring"]:
        view["docstring"] = truncate(row["docstring"], 400)
    calls = json.loads(row["calls"])
    bases = json.loads(row["bases"])
    if bases:
        view["bases"] = bases
    if calls:
        view["calls"] = calls[:25]
    if include_content:
        view["content"] = row["content"]
    elif preview_lines:
        source = row["skeleton"] or row["content"]
        lines = source.split("\n")
        view["preview"] = "\n".join(lines[:preview_lines]) + ("\n…" if len(lines) > preview_lines else "")
    return view


def iter_rows(outcome: SearchOutcome) -> Iterable[tuple[Hit, Any]]:
    for hit in outcome.hits:
        yield hit, outcome.rows[hit.chunk_id]
