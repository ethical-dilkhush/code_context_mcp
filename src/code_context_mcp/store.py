"""SQLite persistence for files, chunks, embeddings, references, notes and runs.

One database file per repository. Keyword search uses an FTS5 table whose
rowids mirror ``chunks.id``; embeddings are float32 blobs on the chunk row.
Connections are per thread (MCP tools run in worker threads) and the database
runs in WAL mode so the CLI and a running server can share it.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np

from .errors import NotFoundError, StoreError

SCHEMA_VERSION = 3

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);

CREATE TABLE IF NOT EXISTS files (
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL UNIQUE,
    language TEXT NOT NULL,
    size INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    status TEXT NOT NULL,            -- indexed | error | skipped
    error TEXT,
    strategy TEXT,
    has_syntax_errors INTEGER NOT NULL DEFAULT 0,
    line_count INTEGER NOT NULL DEFAULT 0,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    indexed_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    uid TEXT NOT NULL UNIQUE,
    file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    path TEXT NOT NULL,
    language TEXT NOT NULL,
    ordinal INTEGER NOT NULL,
    kind TEXT NOT NULL,
    name TEXT NOT NULL,
    qualified_name TEXT NOT NULL,
    start_line INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    signature TEXT NOT NULL DEFAULT '',
    docstring TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL,
    skeleton TEXT,                   -- containers: source with member bodies elided
    parent_uid TEXT,
    owner TEXT,
    calls TEXT NOT NULL DEFAULT '[]',
    bases TEXT NOT NULL DEFAULT '[]',
    text_hash TEXT NOT NULL,
    embedding BLOB,
    embedding_model TEXT
);
CREATE INDEX IF NOT EXISTS chunks_file ON chunks(file_id);
CREATE INDEX IF NOT EXISTS chunks_name ON chunks(name COLLATE NOCASE);
CREATE INDEX IF NOT EXISTS chunks_qname ON chunks(qualified_name COLLATE NOCASE);
CREATE INDEX IF NOT EXISTS chunks_text_hash ON chunks(text_hash);
CREATE INDEX IF NOT EXISTS chunks_parent ON chunks(parent_uid);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    name, qualified_name, signature, docstring, content, terms, path,
    tokenize = 'porter unicode61'
);

CREATE TABLE IF NOT EXISTS refs (
    chunk_id INTEGER NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    kind TEXT NOT NULL               -- call | base
);
CREATE INDEX IF NOT EXISTS refs_name ON refs(name, kind);
CREATE INDEX IF NOT EXISTS refs_chunk ON refs(chunk_id);

CREATE TABLE IF NOT EXISTS imports (
    file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    module TEXT NOT NULL,
    names TEXT NOT NULL DEFAULT '[]',
    line INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS imports_file ON imports(file_id);

CREATE TABLE IF NOT EXISTS notes (
    id INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    body TEXT NOT NULL,
    tags TEXT NOT NULL DEFAULT '[]',
    path TEXT,
    symbol TEXT,
    anchor_hash TEXT,
    author TEXT NOT NULL DEFAULT 'assistant',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    embedding BLOB,
    embedding_model TEXT
);
CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(
    title, body, tags, path, symbol, tokenize = 'porter unicode61'
);

CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY,
    started_at REAL NOT NULL,
    finished_at REAL,
    status TEXT NOT NULL,            -- running | ok | partial | failed
    trigger TEXT NOT NULL,
    stats TEXT NOT NULL DEFAULT '{}',
    errors TEXT NOT NULL DEFAULT '[]'
);
"""

_DROP = """
DROP TABLE IF EXISTS chunks_fts; DROP TABLE IF EXISTS notes_fts;
DROP TABLE IF EXISTS refs; DROP TABLE IF EXISTS imports; DROP TABLE IF EXISTS chunks;
DROP TABLE IF EXISTS files; DROP TABLE IF EXISTS runs; DROP TABLE IF EXISTS meta;
"""

CHUNK_COLUMNS = (
    "id, uid, file_id, path, language, ordinal, kind, name, qualified_name, start_line, end_line, "
    "signature, docstring, content, skeleton, parent_uid, owner, calls, bases, text_hash, embedding_model"
)


def to_blob(vector: np.ndarray) -> bytes:
    return np.asarray(vector, dtype=np.float32).tobytes()


def from_blob(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


@dataclass
class ChunkRecord:
    uid: str
    ordinal: int
    kind: str
    name: str
    qualified_name: str
    start_line: int
    end_line: int
    signature: str
    docstring: str
    content: str
    skeleton: str | None
    parent_uid: str | None
    owner: str | None
    calls: list[str]
    bases: list[str]
    text_hash: str
    terms: str
    embedding: bytes | None = None
    embedding_model: str | None = None


class Store:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._local = threading.local()
        self._connections: list[sqlite3.Connection] = []
        self._conn_lock = threading.Lock()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise StoreError(f"Cannot create the index directory {path.parent}: {exc}") from exc
        self._init_schema()

    # ------------------------------------------------------------------ plumbing

    def _connect(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            return conn
        try:
            conn = sqlite3.connect(self.path, timeout=30.0, isolation_level=None, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("PRAGMA busy_timeout=30000")
        except sqlite3.DatabaseError as exc:
            raise StoreError(
                f"Cannot open the index database {self.path}: {exc}. "
                "If the file is corrupt, delete it and re-index (`code-context index --full`)."
            ) from exc
        self._local.conn = conn
        with self._conn_lock:
            self._connections.append(conn)
        return conn

    @contextmanager
    def _guard(self, action: str) -> Iterator[None]:
        try:
            yield
        except sqlite3.Error as exc:
            raise StoreError(f"Database error while {action}: {exc} (index: {self.path})") from exc

    def query(self, sql: str, params: Sequence[Any] = (), action: str = "reading the index") -> list[sqlite3.Row]:
        with self._guard(action):
            return self._connect().execute(sql, params).fetchall()

    def query_one(self, sql: str, params: Sequence[Any] = (), action: str = "reading the index") -> sqlite3.Row | None:
        with self._guard(action):
            return self._connect().execute(sql, params).fetchone()

    @contextmanager
    def transaction(self, action: str = "writing to the index") -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        with self._guard(action):
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            conn.execute("COMMIT")

    def _init_schema(self) -> None:
        conn = self._connect()
        with self._guard("initialising the index schema"):
            has_meta = conn.execute("SELECT 1 FROM sqlite_master WHERE name='meta'").fetchone()
            version = None
            if has_meta:
                row = conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
                version = int(row[0]) if row else None
            if version is not None and version != SCHEMA_VERSION:
                # Index data is derived and can be rebuilt; notes are preserved when compatible.
                notes = self._export_notes(conn)
                conn.executescript(_DROP + "DROP TABLE IF EXISTS notes;")
                conn.executescript(_SCHEMA)
                self._import_notes(conn, notes)
            else:
                conn.executescript(_SCHEMA)
            conn.execute(
                "INSERT INTO meta(key, value) VALUES('schema_version', ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (str(SCHEMA_VERSION),),
            )

    @staticmethod
    def _export_notes(conn: sqlite3.Connection) -> list[dict]:
        try:
            return [dict(r) for r in conn.execute("SELECT title, body, tags, path, symbol, created_at, updated_at FROM notes")]
        except sqlite3.Error:
            return []

    @staticmethod
    def _import_notes(conn: sqlite3.Connection, notes: list[dict]) -> None:
        for note in notes:
            cur = conn.execute(
                "INSERT INTO notes(title, body, tags, path, symbol, created_at, updated_at) VALUES(?,?,?,?,?,?,?)",
                (note["title"], note["body"], note["tags"], note["path"], note["symbol"], note["created_at"], note["updated_at"]),
            )
            conn.execute(
                "INSERT INTO notes_fts(rowid, title, body, tags, path, symbol) VALUES(?,?,?,?,?,?)",
                (cur.lastrowid, note["title"], note["body"], note["tags"], note["path"] or "", note["symbol"] or ""),
            )

    def close(self) -> None:
        with self._conn_lock:
            for conn in self._connections:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass
            self._connections.clear()
        self._local = threading.local()

    # ------------------------------------------------------------------ meta

    def get_meta(self, key: str, default: str | None = None) -> str | None:
        row = self.query_one("SELECT value FROM meta WHERE key=?", (key,))
        return row[0] if row else default

    def set_meta(self, key: str, value: str, conn: sqlite3.Connection | None = None) -> None:
        sql = "INSERT INTO meta(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value"
        if conn is not None:
            conn.execute(sql, (key, value))
        else:
            with self.transaction("updating index metadata") as c:
                c.execute(sql, (key, value))

    def generation(self) -> int:
        return int(self.get_meta("generation", "0") or 0)

    @staticmethod
    def bump_generation(conn: sqlite3.Connection) -> None:
        conn.execute(
            "INSERT INTO meta(key, value) VALUES('generation', '1') "
            "ON CONFLICT(key) DO UPDATE SET value=CAST(value AS INTEGER) + 1"
        )

    # ------------------------------------------------------------------ files and chunks

    def file_states(self) -> dict[str, sqlite3.Row]:
        return {r["path"]: r for r in self.query("SELECT id, path, size, mtime_ns, content_hash, status FROM files")}

    def get_file(self, path: str) -> sqlite3.Row | None:
        return self.query_one("SELECT * FROM files WHERE path=?", (path,))

    def touch_file(self, path: str, size: int, mtime_ns: int) -> None:
        with self.transaction("updating file metadata") as conn:
            conn.execute("UPDATE files SET size=?, mtime_ns=? WHERE path=?", (size, mtime_ns, path))

    def lookup_embeddings(self, text_hashes: Iterable[str], model: str) -> dict[str, bytes]:
        hashes = list(set(text_hashes))
        found: dict[str, bytes] = {}
        for i in range(0, len(hashes), 500):
            batch = hashes[i : i + 500]
            marks = ",".join("?" * len(batch))
            for row in self.query(
                f"SELECT text_hash, embedding FROM chunks WHERE embedding IS NOT NULL AND embedding_model=? "
                f"AND text_hash IN ({marks})",
                (model, *batch),
            ):
                found[row[0]] = row[1]
        return found

    def _delete_file_rows(self, conn: sqlite3.Connection, file_id: int) -> None:
        conn.execute("DELETE FROM chunks_fts WHERE rowid IN (SELECT id FROM chunks WHERE file_id=?)", (file_id,))
        conn.execute("DELETE FROM chunks WHERE file_id=?", (file_id,))
        conn.execute("DELETE FROM imports WHERE file_id=?", (file_id,))

    def replace_file(
        self,
        *,
        path: str,
        language: str,
        size: int,
        mtime_ns: int,
        content_hash: str,
        status: str,
        error: str | None,
        strategy: str | None,
        has_syntax_errors: bool,
        line_count: int,
        chunks: Sequence[ChunkRecord],
        imports: Sequence[tuple[str, Sequence[str], int]],
    ) -> int:
        """Atomically replace everything stored for ``path``."""
        with self.transaction(f"storing {path}") as conn:
            row = conn.execute("SELECT id FROM files WHERE path=?", (path,)).fetchone()
            values = (
                language, size, mtime_ns, content_hash, status, error, strategy,
                int(has_syntax_errors), line_count, len(chunks), time.time(),
            )  # fmt: skip
            if row:
                file_id = row[0]
                self._delete_file_rows(conn, file_id)
                conn.execute(
                    "UPDATE files SET language=?, size=?, mtime_ns=?, content_hash=?, status=?, error=?, strategy=?, "
                    "has_syntax_errors=?, line_count=?, chunk_count=?, indexed_at=? WHERE id=?",
                    (*values, file_id),
                )
            else:
                file_id = conn.execute(
                    "INSERT INTO files(path, language, size, mtime_ns, content_hash, status, error, strategy, "
                    "has_syntax_errors, line_count, chunk_count, indexed_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                    (path, *values),
                ).lastrowid
            for c in chunks:
                chunk_id = conn.execute(
                    "INSERT INTO chunks(uid, file_id, path, language, ordinal, kind, name, qualified_name, start_line, "
                    "end_line, signature, docstring, content, skeleton, parent_uid, owner, calls, bases, text_hash, "
                    "embedding, embedding_model) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        c.uid, file_id, path, language, c.ordinal, c.kind, c.name, c.qualified_name, c.start_line,
                        c.end_line, c.signature, c.docstring, c.content, c.skeleton, c.parent_uid, c.owner,
                        json.dumps(c.calls), json.dumps(c.bases), c.text_hash, c.embedding, c.embedding_model,
                    ),
                ).lastrowid  # fmt: skip
                conn.execute(
                    "INSERT INTO chunks_fts(rowid, name, qualified_name, signature, docstring, content, terms, path) "
                    "VALUES(?,?,?,?,?,?,?,?)",
                    (chunk_id, c.name, c.qualified_name, c.signature, c.docstring, c.content, c.terms, path),
                )
                conn.executemany(
                    "INSERT INTO refs(chunk_id, name, kind) VALUES(?,?,?)",
                    [(chunk_id, n, "call") for n in c.calls] + [(chunk_id, n, "base") for n in c.bases],
                )
            conn.executemany(
                "INSERT INTO imports(file_id, module, names, line) VALUES(?,?,?,?)",
                [(file_id, module, json.dumps(list(names)), line) for module, names, line in imports],
            )
            self.bump_generation(conn)
        return file_id

    def delete_files(self, paths: Iterable[str]) -> int:
        removed = 0
        with self.transaction("removing deleted files from the index") as conn:
            for path in paths:
                row = conn.execute("SELECT id FROM files WHERE path=?", (path,)).fetchone()
                if row:
                    self._delete_file_rows(conn, row[0])
                    conn.execute("DELETE FROM files WHERE id=?", (row[0],))
                    removed += 1
            if removed:
                self.bump_generation(conn)
        return removed

    def clear_index(self) -> None:
        with self.transaction("clearing the index") as conn:
            conn.execute("DELETE FROM chunks_fts")
            conn.execute("DELETE FROM refs")
            conn.execute("DELETE FROM imports")
            conn.execute("DELETE FROM chunks")
            conn.execute("DELETE FROM files")
            self.bump_generation(conn)

    def pending_embeddings(self, model: str, after_id: int, limit: int) -> list[sqlite3.Row]:
        return self.query(
            "SELECT id, path, language, kind, qualified_name, signature, docstring, content, skeleton, text_hash "
            "FROM chunks WHERE (embedding IS NULL OR embedding_model IS NOT ?) AND id > ? ORDER BY id LIMIT ?",
            (model, after_id, limit),
        )

    def count_pending_embeddings(self, model: str) -> int:
        row = self.query_one("SELECT COUNT(*) FROM chunks WHERE embedding IS NULL OR embedding_model IS NOT ?", (model,))
        return int(row[0]) if row else 0

    def set_embeddings(self, items: Sequence[tuple[int, bytes]], model: str) -> None:
        with self.transaction("saving embeddings") as conn:
            conn.executemany("UPDATE chunks SET embedding=?, embedding_model=? WHERE id=?", [(b, model, i) for i, b in items])
            self.bump_generation(conn)

    def load_vectors(self, model: str) -> tuple[np.ndarray, np.ndarray]:
        """(chunk ids, matrix) of every chunk embedded with ``model``."""
        rows = self.query("SELECT id, embedding FROM chunks WHERE embedding IS NOT NULL AND embedding_model=?", (model,))
        if not rows:
            return np.zeros(0, dtype=np.int64), np.zeros((0, 0), dtype=np.float32)
        ids = np.fromiter((r[0] for r in rows), dtype=np.int64, count=len(rows))
        matrix = np.stack([from_blob(r[1]) for r in rows])
        return ids, matrix

    # ------------------------------------------------------------------ chunk reads

    def chunks_by_ids(self, ids: Sequence[int]) -> dict[int, sqlite3.Row]:
        out: dict[int, sqlite3.Row] = {}
        ids = list(ids)
        for i in range(0, len(ids), 500):
            batch = ids[i : i + 500]
            marks = ",".join("?" * len(batch))
            for row in self.query(f"SELECT {CHUNK_COLUMNS} FROM chunks WHERE id IN ({marks})", batch):
                out[row["id"]] = row
        return out

    def chunk_by_uid(self, uid: str) -> sqlite3.Row:
        row = self.query_one(f"SELECT {CHUNK_COLUMNS} FROM chunks WHERE uid=?", (uid,))
        if row is None:
            raise NotFoundError(
                f"No chunk with id {uid!r}. Chunk ids change when a file is re-indexed; run the search again."
            )
        return row

    def chunks_by_uids(self, uids: Sequence[str]) -> list[sqlite3.Row]:
        if not uids:
            return []
        marks = ",".join("?" * len(uids))
        return self.query(f"SELECT {CHUNK_COLUMNS} FROM chunks WHERE uid IN ({marks})", list(uids))

    def chunks_for_file(self, path: str) -> list[sqlite3.Row]:
        return self.query(f"SELECT {CHUNK_COLUMNS} FROM chunks WHERE path=? ORDER BY ordinal", (path,))

    def children_of(self, uid: str) -> list[sqlite3.Row]:
        return self.query(f"SELECT {CHUNK_COLUMNS} FROM chunks WHERE parent_uid=? ORDER BY ordinal", (uid,))

    def chunks_named(self, name: str, limit: int = 50) -> list[sqlite3.Row]:
        return self.query(
            f"SELECT {CHUNK_COLUMNS} FROM chunks WHERE name=? COLLATE NOCASE OR qualified_name=? COLLATE NOCASE "
            "ORDER BY (name=?) DESC, path LIMIT ?",
            (name, name, name, limit),
        )

    def chunks_qualified_suffix(self, suffix: str, limit: int = 50) -> list[sqlite3.Row]:
        escaped = suffix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        return self.query(
            f"SELECT {CHUNK_COLUMNS} FROM chunks WHERE qualified_name LIKE ? ESCAPE '\\' ORDER BY path LIMIT ?",
            (f"%{escaped}", limit),
        )

    def referencing_chunks(self, name: str, kind: str, limit: int = 200) -> list[sqlite3.Row]:
        return self.query(
            f"SELECT {', '.join('c.' + c.strip() for c in CHUNK_COLUMNS.split(','))} FROM refs r "
            "JOIN chunks c ON c.id = r.chunk_id WHERE r.name=? AND r.kind=? ORDER BY c.path, c.start_line LIMIT ?",
            (name, kind, limit),
        )

    def imports_for_file(self, path: str) -> list[sqlite3.Row]:
        return self.query(
            "SELECT i.module, i.names, i.line FROM imports i JOIN files f ON f.id=i.file_id WHERE f.path=? ORDER BY i.line",
            (path,),
        )

    def all_imports(self) -> list[sqlite3.Row]:
        return self.query("SELECT f.path, f.language, i.module, i.names, i.line FROM imports i JOIN files f ON f.id=i.file_id")

    def indexed_paths(self) -> list[str]:
        return [r[0] for r in self.query("SELECT path FROM files WHERE status != 'skipped' ORDER BY path")]

    def fts_search(self, match: str, limit: int) -> list[tuple[int, float]]:
        # bm25 column weights: name, qualified_name, signature, docstring, content, terms, path
        rows = self.query(
            "SELECT rowid, bm25(chunks_fts, 10.0, 6.0, 4.0, 3.0, 1.0, 2.0, 2.0) AS score FROM chunks_fts "
            "WHERE chunks_fts MATCH ? ORDER BY score LIMIT ?",
            (match, limit),
            action="running the keyword search",
        )
        return [(r[0], -float(r[1])) for r in rows]

    # ------------------------------------------------------------------ notes

    def add_note(
        self, *, title: str, body: str, tags: Sequence[str], path: str | None, symbol: str | None,
        anchor_hash: str | None, author: str, embedding: bytes | None, embedding_model: str | None,
    ) -> int:  # fmt: skip
        now = time.time()
        with self.transaction("saving the note") as conn:
            note_id = conn.execute(
                "INSERT INTO notes(title, body, tags, path, symbol, anchor_hash, author, created_at, updated_at, "
                "embedding, embedding_model) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (title, body, json.dumps(list(tags)), path, symbol, anchor_hash, author, now, now, embedding, embedding_model),
            ).lastrowid
            conn.execute(
                "INSERT INTO notes_fts(rowid, title, body, tags, path, symbol) VALUES(?,?,?,?,?,?)",
                (note_id, title, body, " ".join(tags), path or "", symbol or ""),
            )
        return int(note_id)

    def update_note(self, note_id: int, fields: dict[str, Any]) -> None:
        if not fields:
            return
        fields = {**fields, "updated_at": time.time()}
        assignments = ", ".join(f"{k}=?" for k in fields)
        with self.transaction("updating the note") as conn:
            cur = conn.execute(f"UPDATE notes SET {assignments} WHERE id=?", (*fields.values(), note_id))
            if cur.rowcount == 0:
                raise NotFoundError(f"No note with id {note_id}")
            row = conn.execute("SELECT title, body, tags, path, symbol FROM notes WHERE id=?", (note_id,)).fetchone()
            conn.execute("DELETE FROM notes_fts WHERE rowid=?", (note_id,))
            conn.execute(
                "INSERT INTO notes_fts(rowid, title, body, tags, path, symbol) VALUES(?,?,?,?,?,?)",
                (note_id, row["title"], row["body"], " ".join(json.loads(row["tags"])), row["path"] or "", row["symbol"] or ""),
            )

    def delete_note(self, note_id: int) -> None:
        with self.transaction("deleting the note") as conn:
            cur = conn.execute("DELETE FROM notes WHERE id=?", (note_id,))
            if cur.rowcount == 0:
                raise NotFoundError(f"No note with id {note_id}")
            conn.execute("DELETE FROM notes_fts WHERE rowid=?", (note_id,))

    def get_note(self, note_id: int) -> sqlite3.Row:
        row = self.query_one("SELECT * FROM notes WHERE id=?", (note_id,))
        if row is None:
            raise NotFoundError(f"No note with id {note_id}")
        return row

    def list_notes(self, limit: int = 100) -> list[sqlite3.Row]:
        return self.query("SELECT * FROM notes ORDER BY updated_at DESC LIMIT ?", (limit,))

    def notes_for_paths(self, paths: Sequence[str]) -> list[sqlite3.Row]:
        if not paths:
            return []
        marks = ",".join("?" * len(paths))
        return self.query(f"SELECT * FROM notes WHERE path IN ({marks}) ORDER BY updated_at DESC", list(paths))

    def notes_fts_search(self, match: str, limit: int) -> list[tuple[int, float]]:
        rows = self.query(
            "SELECT rowid, bm25(notes_fts, 5.0, 1.0, 3.0, 2.0, 3.0) FROM notes_fts WHERE notes_fts MATCH ? "
            "ORDER BY 2 LIMIT ?",
            (match, limit),
            action="searching notes",
        )
        return [(r[0], -float(r[1])) for r in rows]

    def note_vectors(self, model: str) -> list[tuple[int, np.ndarray]]:
        rows = self.query("SELECT id, embedding FROM notes WHERE embedding IS NOT NULL AND embedding_model=?", (model,))
        return [(r[0], from_blob(r[1])) for r in rows]

    def notes_missing_embeddings(self, model: str) -> list[sqlite3.Row]:
        return self.query("SELECT id, title, body, tags FROM notes WHERE embedding IS NULL OR embedding_model IS NOT ?", (model,))

    def set_note_embedding(self, note_id: int, blob: bytes, model: str) -> None:
        with self.transaction("saving note embedding") as conn:
            conn.execute("UPDATE notes SET embedding=?, embedding_model=? WHERE id=?", (blob, model, note_id))

    # ------------------------------------------------------------------ runs and stats

    def start_run(self, trigger: str) -> int:
        with self.transaction("recording the indexing run") as conn:
            return int(
                conn.execute(
                    "INSERT INTO runs(started_at, status, trigger) VALUES(?, 'running', ?)", (time.time(), trigger)
                ).lastrowid
            )

    def finish_run(self, run_id: int, status: str, stats: dict, errors: list) -> None:
        with self.transaction("recording the indexing run") as conn:
            conn.execute(
                "UPDATE runs SET finished_at=?, status=?, stats=?, errors=? WHERE id=?",
                (time.time(), status, json.dumps(stats), json.dumps(errors[:200]), run_id),
            )
            conn.execute("DELETE FROM runs WHERE id NOT IN (SELECT id FROM runs ORDER BY id DESC LIMIT 50)")

    def recent_runs(self, limit: int = 5) -> list[sqlite3.Row]:
        return self.query("SELECT * FROM runs ORDER BY id DESC LIMIT ?", (limit,))

    def stats(self) -> dict[str, Any]:
        files = self.query("SELECT status, COUNT(*) AS n FROM files GROUP BY status")
        languages = self.query(
            "SELECT f.language, COUNT(DISTINCT f.id) AS files, COUNT(c.id) AS chunks FROM files f "
            "LEFT JOIN chunks c ON c.file_id=f.id WHERE f.status='indexed' GROUP BY f.language ORDER BY files DESC"
        )
        kinds = self.query("SELECT kind, COUNT(*) AS n FROM chunks GROUP BY kind ORDER BY n DESC")
        embedded = self.query("SELECT embedding_model, COUNT(*) AS n FROM chunks WHERE embedding IS NOT NULL GROUP BY embedding_model")
        totals = self.query_one("SELECT COUNT(*) AS chunks, COALESCE(SUM(embedding IS NULL), 0) AS missing FROM chunks")
        notes = self.query_one("SELECT COUNT(*) FROM notes")
        return {
            "files_by_status": {r["status"]: r["n"] for r in files},
            "languages": [dict(r) for r in languages],
            "chunk_kinds": {r["kind"]: r["n"] for r in kinds},
            "chunks": totals["chunks"] if totals else 0,
            "chunks_without_embedding": totals["missing"] if totals else 0,
            "embeddings_by_model": {r["embedding_model"]: r["n"] for r in embedded},
            "notes": notes[0] if notes else 0,
        }

    def error_files(self, limit: int = 20) -> list[sqlite3.Row]:
        return self.query(
            "SELECT path, status, error FROM files WHERE status != 'indexed' OR error IS NOT NULL ORDER BY path LIMIT ?",
            (limit,),
        )
