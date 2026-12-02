"""Incremental indexing: scan, parse changed files, store chunks, embed.

A run has two phases so a broken embedding backend never blocks indexing:

1. *Structure*: every new or changed file is parsed and its chunks, imports
   and references are written in one transaction per file. Unchanged files
   (same size and mtime, or same content hash) are not read or parsed again.
   Chunks whose text was already embedded anywhere in the index reuse that
   vector, which also makes renames and moves free.
2. *Embedding*: chunks without a vector for the current model are embedded in
   batches. A failure stops this phase, keyword search keeps working, and the
   next run picks up the remaining chunks.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from . import chunker, languages
from .chunker import parse_source
from .config import Settings
from .embeddings import EmbedderHandle, chunk_embedding_text
from .errors import CodeContextError, EmbeddingError
from .languages import get_spec
from .models import Chunk, ParsedFile
from .scanner import ScannedFile, scan_repository
from .store import ChunkRecord, Store, to_blob
from .textutil import identifier_terms, sha256_text, short_hash

log = logging.getLogger(__name__)

EMBED_BATCH = 64
BINARY_SNIFF_BYTES = 8192


def _parser_fingerprint() -> str:
    """Changes whenever the chunking code changes, forcing a re-parse of every file."""
    digest = hashlib.sha1()
    for module in (chunker, languages):
        try:
            digest.update(Path(module.__file__ or "").read_bytes())
        except OSError:
            digest.update(module.__name__.encode())
    return digest.hexdigest()[:16]


@dataclass
class Progress:
    phase: str = "idle"  # idle | scanning | parsing | embedding | done | failed
    trigger: str = ""
    started_at: float | None = None
    finished_at: float | None = None
    files_total: int = 0
    files_done: int = 0
    chunks_to_embed: int = 0
    chunks_embedded: int = 0
    current: str = ""

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if self.started_at:
            end = self.finished_at or time.time()
            data["elapsed_seconds"] = round(end - self.started_at, 2)
        return data


@dataclass
class IndexReport:
    status: str = "ok"  # ok | partial | failed
    repo_root: str = ""
    scan_method: str = ""
    files_scanned: int = 0
    files_added: int = 0
    files_updated: int = 0
    files_unchanged: int = 0
    files_removed: int = 0
    files_failed: int = 0
    files_skipped_binary: int = 0
    skipped_during_scan: dict[str, int] = field(default_factory=dict)
    chunks_written: int = 0
    embeddings_reused: int = 0
    chunks_embedded: int = 0
    chunks_pending_embedding: int = 0
    embedder: str = ""
    duration_seconds: float = 0.0
    errors: list[dict[str, str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _decode(data: bytes) -> tuple[str, str | None]:
    try:
        text = data.decode("utf-8")
        warning = None
    except UnicodeDecodeError:
        text = data.decode("utf-8", "replace")
        warning = "not valid UTF-8; undecodable bytes were replaced"
    if text.startswith("\ufeff"):
        text = text[1:]
    return text.replace("\r\n", "\n"), warning


def _fallback_parse(text: str, language: str) -> ParsedFile:
    return ParsedFile(language=language, chunks=chunker._chunk_lines(text), strategy="lines")


class Indexer:
    def __init__(self, settings: Settings, store: Store, embedders: EmbedderHandle) -> None:
        self.settings = settings
        self.store = store
        self.embedders = embedders
        self.progress = Progress()
        self.last_report: IndexReport | None = None
        self._lock = threading.Lock()

    @property
    def running(self) -> bool:
        return self._lock.locked()

    # ------------------------------------------------------------------ public

    def index(self, *, full: bool = False, trigger: str = "manual") -> IndexReport:
        """Bring the index in line with the repository. Blocks if a run is already active."""
        with self._lock:
            return self._run(full=full, trigger=trigger)

    def embed_pending(self) -> int:
        with self._lock:
            report = IndexReport()
            self._embed_phase(report)
            return report.chunks_embedded

    # ------------------------------------------------------------------ run

    def _run(self, *, full: bool, trigger: str) -> IndexReport:
        started = time.time()
        report = IndexReport(repo_root=str(self.settings.repo_root))
        self.progress = Progress(phase="scanning", trigger=trigger, started_at=started)
        run_id = self.store.start_run(trigger)
        try:
            fingerprint = _parser_fingerprint()
            if self.store.get_meta("parser_fingerprint") != fingerprint:
                if self.store.get_meta("parser_fingerprint") is not None:
                    report.warnings.append("Chunking logic changed since the last run; re-parsing every file.")
                full = True

            scan = scan_repository(self.settings)
            report.scan_method = scan.method
            report.files_scanned = len(scan.files)
            report.skipped_during_scan = dict(scan.skipped)

            self.progress.phase = "parsing"
            self.progress.files_total = len(scan.files)
            states = self.store.file_states()
            model_name = self._model_name_for_reuse()

            for scanned in scan.files:
                self.progress.current = scanned.path
                try:
                    self._index_file(scanned, states.get(scanned.path), full, model_name, report)
                except CodeContextError as exc:
                    report.files_failed += 1
                    report.errors.append({"path": scanned.path, "error": str(exc)})
                self.progress.files_done += 1

            seen = {f.path for f in scan.files}
            removed = [path for path in states if path not in seen]
            if removed:
                report.files_removed = self.store.delete_files(removed)

            self.store.set_meta("parser_fingerprint", fingerprint)
            self._embed_phase(report)
            self.store.set_meta("last_indexed_at", str(time.time()))
            if report.errors or report.chunks_pending_embedding:
                report.status = "partial"
        except CodeContextError as exc:
            report.status = "failed"
            report.errors.append({"path": "", "error": str(exc)})
        except Exception as exc:  # never let an indexing bug take the server down
            log.exception("indexing failed")
            report.status = "failed"
            report.errors.append({"path": "", "error": f"Unexpected error: {exc!r}"})
        finally:
            report.duration_seconds = round(time.time() - started, 2)
            self.progress.phase = "failed" if report.status == "failed" else "done"
            self.progress.finished_at = time.time()
            self.progress.current = ""
            self.last_report = report
            try:
                summary = {k: v for k, v in report.as_dict().items() if k not in ("errors", "warnings")}
                self.store.finish_run(run_id, report.status, summary, report.errors)
            except CodeContextError:
                log.exception("could not record the indexing run")
        return report

    def _model_name_for_reuse(self) -> str | None:
        """The embedder name, if it is already loaded or cheap to know, for vector reuse during parsing."""
        try:
            return self.embedders.get().name
        except EmbeddingError:
            return None

    def _index_file(
        self, scanned: ScannedFile, previous, full: bool, model_name: str | None, report: IndexReport
    ) -> None:
        unchanged_stat = (
            previous is not None and previous["size"] == scanned.size and previous["mtime_ns"] == scanned.mtime_ns
        )
        if unchanged_stat and not full:
            report.files_unchanged += 1
            return
        try:
            data = scanned.abs_path.read_bytes()
        except OSError as exc:
            raise CodeContextError(f"could not read file: {exc}") from exc
        content_hash = hashlib.sha256(data).hexdigest()
        if previous is not None and previous["content_hash"] == content_hash and not full:
            self.store.touch_file(scanned.path, scanned.size, scanned.mtime_ns)
            report.files_unchanged += 1
            return

        is_new = previous is None
        common = dict(
            path=scanned.path,
            language=scanned.language,
            size=scanned.size,
            mtime_ns=scanned.mtime_ns,
            content_hash=content_hash,
        )
        if b"\0" in data[:BINARY_SNIFF_BYTES]:
            self.store.replace_file(
                **common, status="skipped", error="binary content", strategy=None,
                has_syntax_errors=False, line_count=0, chunks=[], imports=[],
            )  # fmt: skip
            report.files_skipped_binary += 1
            return

        text, decode_warning = _decode(data)
        spec = get_spec(scanned.language)
        assert spec is not None
        notes: list[str] = [decode_warning] if decode_warning else []
        try:
            parsed = parse_source(text, spec)
        except Exception as exc:  # a grammar crash: still index the file as plain text
            log.warning("parser failed on %s: %r", scanned.path, exc)
            parsed = _fallback_parse(text, spec.name)
            notes.append(f"structural parse failed ({exc!r}); indexed as plain text blocks")
        if parsed.has_syntax_errors:
            notes.append("source has syntax errors; chunks around them may be approximate")

        records = self._records(scanned.path, scanned.language, parsed.chunks)
        if model_name and records:
            reusable = self.store.lookup_embeddings((r.text_hash for r in records), model_name)
            for record in records:
                blob = reusable.get(record.text_hash)
                if blob is not None:
                    record.embedding, record.embedding_model = blob, model_name
                    report.embeddings_reused += 1

        self.store.replace_file(
            **common,
            status="indexed",
            error="; ".join(notes) or None,
            strategy=parsed.strategy,
            has_syntax_errors=parsed.has_syntax_errors,
            line_count=text.count("\n") + 1,
            chunks=records,
            imports=[(imp.module, imp.names, imp.line) for imp in parsed.imports],
        )
        report.chunks_written += len(records)
        if is_new:
            report.files_added += 1
        else:
            report.files_updated += 1

    def _records(self, path: str, language: str, chunks: list[Chunk]) -> list[ChunkRecord]:
        uids: list[str] = []
        seen: dict[str, int] = {}
        for chunk in chunks:
            key = f"{path}\0{chunk.kind}\0{chunk.qualified_name}"
            occurrence = seen.get(key, 0)
            seen[key] = occurrence + 1
            uids.append(short_hash(f"{key}\0{occurrence}", 16))

        records: list[ChunkRecord] = []
        for ordinal, chunk in enumerate(chunks):
            skeleton = chunk.index_text if chunk.index_text and chunk.index_text != chunk.content else None
            body = skeleton or chunk.content
            # The reuse key leaves the path out so moved or renamed code keeps its vector.
            reuse_key = chunk_embedding_text(
                path="", language=language, kind=chunk.kind, qualified_name=chunk.qualified_name,
                signature=chunk.signature, docstring=chunk.docstring, body=body,
            )  # fmt: skip
            records.append(
                ChunkRecord(
                    uid=uids[ordinal],
                    ordinal=ordinal,
                    kind=chunk.kind,
                    name=chunk.name,
                    qualified_name=chunk.qualified_name,
                    start_line=chunk.start_line,
                    end_line=chunk.end_line,
                    signature=chunk.signature,
                    docstring=chunk.docstring,
                    content=chunk.content,
                    skeleton=skeleton,
                    parent_uid=uids[chunk.parent] if chunk.parent is not None else None,
                    owner=chunk.owner,
                    calls=list(chunk.calls),
                    bases=list(chunk.bases),
                    text_hash=sha256_text(reuse_key),
                    terms=identifier_terms(f"{chunk.qualified_name} {chunk.signature} {body}"),
                )
            )
        return records

    # ------------------------------------------------------------------ embeddings

    def _embed_phase(self, report: IndexReport) -> None:
        try:
            embedder = self.embedders.get()
        except EmbeddingError as exc:
            report.errors.append({"path": "", "error": f"Embeddings unavailable, keyword search only: {exc}"})
            report.chunks_pending_embedding = self.store.stats()["chunks_without_embedding"]
            return
        report.embedder = embedder.name
        if self.embedders.warning:
            report.warnings.append(self.embedders.warning)

        total = self.store.count_pending_embeddings(embedder.name)
        self.progress.phase = "embedding"
        self.progress.chunks_to_embed = total
        self.progress.chunks_embedded = 0
        after = 0
        while True:
            rows = self.store.pending_embeddings(embedder.name, after, EMBED_BATCH)
            if not rows:
                break
            after = rows[-1]["id"]
            texts = [
                chunk_embedding_text(
                    path=r["path"], language=r["language"], kind=r["kind"], qualified_name=r["qualified_name"],
                    signature=r["signature"], docstring=r["docstring"], body=r["skeleton"] or r["content"],
                )  # fmt: skip
                for r in rows
            ]
            try:
                vectors = embedder.embed_documents(texts)
            except EmbeddingError as exc:
                report.errors.append({"path": "", "error": f"Embedding stopped, keyword search still works: {exc}"})
                break
            self.store.set_embeddings([(r["id"], to_blob(v)) for r, v in zip(rows, vectors)], embedder.name)
            report.chunks_embedded += len(rows)
            self.progress.chunks_embedded += len(rows)

        for note in self.store.notes_missing_embeddings(embedder.name):
            try:
                vector = embedder.embed_documents([f"{note['title']}\n{note['body']}"])[0]
            except EmbeddingError:
                break
            self.store.set_note_embedding(note["id"], to_blob(vector), embedder.name)

        report.chunks_pending_embedding = self.store.count_pending_embeddings(embedder.name)
        self.store.set_meta("embedder", embedder.name)
