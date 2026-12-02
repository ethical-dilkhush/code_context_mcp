"""High-level operations shared by the MCP server and the CLI."""

from __future__ import annotations

import json
import logging
import posixpath
import threading
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import Settings
from .embeddings import EmbedderHandle
from .errors import CodeContextError, EmbeddingError, NotFoundError
from .indexer import Indexer, IndexReport
from .relations import Relations
from .scanner import PathFilter, scan_repository
from .search import Filters, SearchEngine, chunk_view, iter_rows
from .store import Store, to_blob
from .textutil import truncate

log = logging.getLogger(__name__)

MAX_FILE_LINES = 2000
CONTEXT_FULL_RESULTS = 3
CONTEXT_MAX_LINES = 150
ENTRY_POINT_STEMS = frozenset({"main", "__main__", "cli", "app", "server", "index", "manage", "wsgi", "asgi"})


def _iso(ts: float | None) -> str | None:
    return datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec="seconds") if ts else None


def _clip_lines(text: str, limit: int) -> tuple[str, bool]:
    lines = text.split("\n")
    if len(lines) <= limit:
        return text, False
    return "\n".join(lines[:limit]) + f"\n… ({len(lines) - limit} more lines; use get_code for the full source)", True


class CodeContext:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.store = Store(settings.db_path)
        self.embedders = EmbedderHandle(settings)
        self.indexer = Indexer(settings, self.store, self.embedders)
        self.search_engine = SearchEngine(self.store, self.embedders)
        self.relations = Relations(self.store)
        self._background: threading.Thread | None = None
        self.watching = False
        self.store.set_meta("repo_root", str(settings.repo_root))

    def close(self) -> None:
        self.store.close()

    # ------------------------------------------------------------------ indexing

    def index(self, *, full: bool = False, trigger: str = "manual") -> dict[str, Any]:
        report = self.indexer.index(full=full, trigger=trigger)
        return self._report_view(report)

    def index_in_background(self, *, full: bool = False, trigger: str = "manual") -> bool:
        if self.indexer.running or (self._background and self._background.is_alive()):
            return False

        def run() -> None:
            try:
                self.indexer.index(full=full, trigger=trigger)
            except Exception:  # pragma: no cover - the indexer already records failures
                log.exception("background indexing failed")

        self._background = threading.Thread(target=run, name="code-context-index", daemon=True)
        self._background.start()
        return True

    def _report_view(self, report: IndexReport) -> dict[str, Any]:
        data = report.as_dict()
        data["errors"] = data["errors"][:25]
        data["summary"] = (
            f"{report.status.upper()}: {report.files_scanned} files scanned, {report.files_added} added, "
            f"{report.files_updated} updated, {report.files_removed} removed, {report.files_unchanged} unchanged; "
            f"{report.chunks_written} chunks written, {report.chunks_embedded} embedded, "
            f"{report.embeddings_reused} embeddings reused in {report.duration_seconds}s"
        )
        return data

    def freshness(self) -> dict[str, Any]:
        """Files changed on disk since the last index run (stat only, nothing is read)."""
        scan = scan_repository(self.settings)
        states = self.store.file_states()
        new = [f.path for f in scan.files if f.path not in states]
        changed = [
            f.path
            for f in scan.files
            if f.path in states and (states[f.path]["size"] != f.size or states[f.path]["mtime_ns"] != f.mtime_ns)
        ]
        seen = {f.path for f in scan.files}
        deleted = [p for p in states if p not in seen]
        return {
            "up_to_date": not (new or changed or deleted),
            "new_files": len(new),
            "changed_files": len(changed),
            "deleted_files": len(deleted),
            "examples": (new + changed + deleted)[:10],
        }

    def status(self, *, check_freshness: bool = True) -> dict[str, Any]:
        stats = self.store.stats()
        runs = self.store.recent_runs(3)
        indexed_files = stats["files_by_status"].get("indexed", 0)
        if self.indexer.running:
            state = "indexing"
        elif not runs or (indexed_files == 0 and runs[0]["status"] != "ok"):
            state = "not_indexed"
        else:
            state = "ready"
        out: dict[str, Any] = {
            "state": state,
            "repo_root": str(self.settings.repo_root),
            "database": str(self.settings.db_path),
            "embedder": {
                "configured": self.settings.embedder,
                "active": self.embedders.get().name if self.embedders.loaded else self.store.get_meta("embedder"),
                "warning": self.embedders.warning,
            },
            "watching_for_changes": self.watching,
            "last_indexed_at": _iso(float(self.store.get_meta("last_indexed_at") or 0) or None),
            "stats": stats,
        }
        if self.indexer.running or self.indexer.progress.phase not in ("idle",):
            out["progress"] = self.indexer.progress.as_dict()
        if runs:
            out["recent_runs"] = [
                {
                    "status": r["status"],
                    "trigger": r["trigger"],
                    "started_at": _iso(r["started_at"]),
                    "finished_at": _iso(r["finished_at"]),
                    "stats": json.loads(r["stats"]),
                    "errors": json.loads(r["errors"])[:10],
                }
                for r in runs
            ]
        problems = self.store.error_files(20)
        if problems:
            out["files_with_issues"] = [{"path": p["path"], "status": p["status"], "issue": p["error"]} for p in problems]
        if check_freshness and state != "indexing":
            try:
                out["freshness"] = self.freshness()
            except OSError as exc:
                out["freshness"] = {"error": f"Could not scan the repository: {exc}"}
        return out

    def _require_index(self) -> list[str]:
        """Raise if nothing is indexed yet; return warnings about an in-progress run."""
        stats_row = self.store.query_one("SELECT COUNT(*) FROM chunks")
        if not stats_row or stats_row[0] == 0:
            if self.indexer.running:
                raise CodeContextError(
                    "The repository is being indexed and no chunks are stored yet; check index_status and retry shortly."
                )
            raise CodeContextError(
                f"Nothing is indexed for {self.settings.repo_root} yet. Run the index_repository tool "
                "(or `code-context index`) first."
            )
        if self.indexer.running:
            p = self.indexer.progress
            return [f"Indexing in progress ({p.phase}, {p.files_done}/{p.files_total} files); results may be incomplete."]
        return []

    # ------------------------------------------------------------------ search and retrieval

    def search(
        self,
        query: str,
        *,
        mode: str = "hybrid",
        limit: int = 10,
        language: str | None = None,
        kind: str | None = None,
        path: str | None = None,
        preview_lines: int = 12,
        include_notes: bool = True,
    ) -> dict[str, Any]:
        warnings = self._require_index()
        outcome = self.search_engine.search(
            query, mode=mode, limit=limit, filters=Filters(language=language, kind=kind, path=path)
        )
        results = []
        paths: list[str] = []
        for hit, row in iter_rows(outcome):
            view = chunk_view(row, preview_lines=preview_lines)
            view["score"] = round(hit.score, 5)
            view["matched_by"] = hit.matched_by
            if hit.semantic_score is not None:
                view["semantic_similarity"] = hit.semantic_score
            results.append(view)
            paths.append(row["path"])
        out: dict[str, Any] = {
            "query": query,
            "mode": outcome.mode,
            "embedder": outcome.embedder,
            "result_count": len(results),
            "results": results,
        }
        if include_notes:
            notes = self._notes_for(query, paths)
            if notes:
                out["notes"] = notes
        warnings += outcome.warnings
        if not results:
            warnings.append("No matches. Try other words, a different mode, or fewer filters.")
        if warnings:
            out["warnings"] = warnings
        return out

    def get_chunk(self, chunk_id: str, *, context_lines: int = 0) -> dict[str, Any]:
        row = self.store.chunk_by_uid(chunk_id)
        view = chunk_view(row, include_content=True)
        if row["parent_uid"]:
            parents = self.store.chunks_by_uids([row["parent_uid"]])
            if parents:
                view["parent"] = {"chunk_id": parents[0]["uid"], "qualified_name": parents[0]["qualified_name"]}
        members = self.store.children_of(row["uid"])
        if members:
            view["members"] = [
                {"chunk_id": m["uid"], "kind": m["kind"], "name": m["name"], "lines": f"{m['start_line']}-{m['end_line']}"}
                for m in members
            ]
        view["file_changed_since_index"] = self._file_changed(row["path"])
        if context_lines > 0:
            try:
                ctx = self.read_file(
                    row["path"],
                    start_line=max(1, row["start_line"] - context_lines),
                    end_line=row["end_line"] + context_lines,
                )
                view["with_context"] = ctx
            except CodeContextError as exc:
                view["with_context_error"] = str(exc)
        notes = [self._note_view(n) for n in self.store.notes_for_paths([row["path"]])]
        if notes:
            view["notes"] = notes
        return view

    def _resolve_repo_path(self, path: str) -> tuple[str, Path]:
        raw = (path or "").strip()
        if not raw:
            raise CodeContextError("A file path is required.")
        root = self.settings.repo_root
        candidate = Path(raw)
        absolute = (candidate if candidate.is_absolute() else root / candidate).resolve()
        try:
            relative = absolute.relative_to(root).as_posix()
        except ValueError:
            raise CodeContextError(f"{path!r} is outside the indexed repository {root}") from None
        return relative, absolute

    def read_file(self, path: str, *, start_line: int | None = None, end_line: int | None = None) -> dict[str, Any]:
        relative, absolute = self._resolve_repo_path(path)
        if not absolute.is_file():
            raise NotFoundError(f"File not found in the repository: {relative}")
        try:
            data = absolute.read_bytes()
        except OSError as exc:
            raise CodeContextError(f"Could not read {relative}: {exc}") from exc
        if b"\0" in data[:8192]:
            raise CodeContextError(f"{relative} looks like a binary file")
        lines = data.decode("utf-8", "replace").replace("\r\n", "\n").split("\n")
        total = len(lines)
        start = max(1, start_line or 1)
        end = min(total, end_line or total)
        if start > total:
            raise CodeContextError(f"{relative} has only {total} lines")
        truncated = end - start + 1 > MAX_FILE_LINES
        if truncated:
            end = start + MAX_FILE_LINES - 1
        return {
            "path": relative,
            "start_line": start,
            "end_line": end,
            "total_lines": total,
            "truncated": truncated,
            "content": "\n".join(lines[start - 1 : end]),
        }

    def outline(self, path: str) -> dict[str, Any]:
        relative, _ = self._resolve_repo_path(path)
        file_row = self.store.get_file(relative)
        if file_row is None:
            raise NotFoundError(
                f"{relative} is not in the index (unsupported type, ignored, or not indexed yet). "
                "Use read_file to read it directly."
            )
        chunks = self.store.chunks_for_file(relative)
        depth: dict[str, int] = {}
        symbols = []
        for row in chunks:
            level = depth.get(row["parent_uid"], -1) + 1 if row["parent_uid"] else 0
            depth[row["uid"]] = level
            entry = {
                "chunk_id": row["uid"],
                "kind": row["kind"],
                "name": row["qualified_name"],
                "lines": f"{row['start_line']}-{row['end_line']}",
                "depth": level,
            }
            if row["signature"] and row["kind"] not in ("module", "block"):
                entry["signature"] = row["signature"]
            if row["docstring"]:
                entry["summary"] = truncate(row["docstring"].split("\n")[0], 160)
            symbols.append(entry)
        deps = self.relations.file_dependencies(relative)
        out = {
            "path": relative,
            "language": file_row["language"],
            "lines": file_row["line_count"],
            "parse_strategy": file_row["strategy"],
            "issues": file_row["error"],
            "file_changed_since_index": self._file_changed(relative),
            "symbols": symbols,
            "imports": [{"module": i["module"], "line": i["line"], "resolves_to": i["resolved"]} for i in deps["imports"]],
            "imported_by": deps["imported_by"],
        }
        notes = [self._note_view(n) for n in self.store.notes_for_paths([relative])]
        if notes:
            out["notes"] = notes
        return out

    def find_symbol(self, name: str, *, kind: str | None = None, limit: int = 20) -> dict[str, Any]:
        self._require_index()
        name = (name or "").strip()
        if not name:
            raise CodeContextError("A symbol name is required.")
        rows = self.relations.definitions(name)
        if not rows and ("." in name or "::" in name):
            rows = [r for r in self.store.chunks_qualified_suffix(name.replace("::", ".")) if r["kind"] not in ("module", "block")]
        if not rows:
            rows = [r for r in self.store.chunks_qualified_suffix("." + name) if r["kind"] not in ("module", "block")]
        if kind:
            rows = [r for r in rows if r["kind"].lower() == kind.lower()]
        matches = [chunk_view(r, preview_lines=6) for r in rows[:limit]]
        out: dict[str, Any] = {"symbol": name, "match_count": len(rows), "matches": matches}
        if not rows:
            out["hint"] = "No definition with that name. Try search_code for a fuzzy or natural-language search."
        return out

    def _chunk_for(self, chunk_id: str | None, symbol: str | None):
        if chunk_id:
            return self.store.chunk_by_uid(chunk_id)
        if symbol:
            found = self.find_symbol(symbol, limit=1)
            if not found["matches"]:
                raise NotFoundError(f"No definition named {symbol!r} in the index.")
            return self.store.chunk_by_uid(found["matches"][0]["chunk_id"])
        raise CodeContextError("Pass either chunk_id or symbol.")

    def related(self, *, chunk_id: str | None = None, symbol: str | None = None, depth: int = 1) -> dict[str, Any]:
        self._require_index()
        row = self._chunk_for(chunk_id, symbol)
        return self.relations.related(row, depth=max(1, min(int(depth), 4)))

    def call_graph(
        self, *, chunk_id: str | None = None, symbol: str | None = None, direction: str = "out", depth: int = 2
    ) -> dict[str, Any]:
        self._require_index()
        if direction not in ("in", "out"):
            raise CodeContextError("direction must be 'out' (what it calls) or 'in' (what calls it)")
        row = self._chunk_for(chunk_id, symbol)
        return self.relations.call_graph(row, depth=depth, direction=direction)

    def context(self, query: str, *, limit: int = 6, language: str | None = None, path: str | None = None) -> dict[str, Any]:
        """Everything an assistant needs to start on a task, in one call."""
        found = self.search(query, limit=limit, language=language, path=path, preview_lines=8)
        primary = []
        for view in found["results"][:CONTEXT_FULL_RESULTS]:
            row = self.store.chunk_by_uid(view["chunk_id"])
            content, clipped = _clip_lines(row["content"], CONTEXT_MAX_LINES)
            callees, external = self.relations.callees(row)
            callers, total = self.relations.callers(row)
            entry = {k: v for k, v in view.items() if k != "preview"}
            entry["content"] = content
            entry["content_truncated"] = clipped
            entry["relationships"] = {
                "calls": [
                    {"name": c["name"], "location": c["targets"][0]["location"], "chunk_id": c["targets"][0]["chunk_id"]}
                    for c in callees[:12]
                ],
                "external_calls": external[:12],
                "called_by": [{"name": c["qualified_name"], "location": c["location"], "chunk_id": c["chunk_id"]} for c in callers[:8]],
                "called_by_total": total,
            }
            primary.append(entry)
        out: dict[str, Any] = {
            "query": query,
            "primary": primary,
            "also_relevant": found["results"][CONTEXT_FULL_RESULTS:],
        }
        if found.get("notes"):
            out["notes"] = found["notes"]
        if found.get("warnings"):
            out["warnings"] = found["warnings"]
        out["next_steps"] = (
            "Use get_code(chunk_id) for complete source, get_related(chunk_id) to follow calls and inheritance, "
            "and save_note to record what you learn for future sessions."
        )
        return out

    def overview(self) -> dict[str, Any]:
        self._require_index()
        stats = self.store.stats()
        paths = self.store.indexed_paths()
        directories = Counter(p.split("/", 1)[0] if "/" in p else "." for p in paths)
        entry_points = [
            p for p in paths if posixpath.splitext(posixpath.basename(p))[0].lower() in ENTRY_POINT_STEMS
        ][:15]
        popular = self.store.query(
            "SELECT r.name, COUNT(DISTINCT r.chunk_id) AS uses FROM refs r WHERE r.kind='call' "
            "AND EXISTS (SELECT 1 FROM chunks c WHERE c.name = r.name AND c.kind NOT IN ('module','block','section')) "
            "GROUP BY r.name ORDER BY uses DESC LIMIT 15"
        )
        key_symbols = []
        for row in popular:
            defs = self.relations.definitions(row["name"])
            if defs:
                key_symbols.append(
                    {
                        "name": defs[0]["qualified_name"],
                        "kind": defs[0]["kind"],
                        "location": f"{defs[0]['path']}:{defs[0]['start_line']}",
                        "referenced_by_chunks": row["uses"],
                        "chunk_id": defs[0]["uid"],
                    }
                )
        containers = self.store.query(
            "SELECT p.uid, p.qualified_name, p.kind, p.path, p.start_line, COUNT(c.id) AS members FROM chunks p "
            "JOIN chunks c ON c.parent_uid = p.uid GROUP BY p.id ORDER BY members DESC LIMIT 10"
        )
        readme = self.store.query_one(
            "SELECT content FROM chunks WHERE kind='section' AND path IN (SELECT path FROM files "
            "WHERE lower(path) IN ('readme.md','readme.markdown','docs/readme.md')) ORDER BY ordinal LIMIT 1"
        )
        out: dict[str, Any] = {
            "repo_root": str(self.settings.repo_root),
            "files": len(paths),
            "chunks": stats["chunks"],
            "languages": stats["languages"],
            "chunk_kinds": stats["chunk_kinds"],
            "top_level": [{"directory": d, "files": n} for d, n in directories.most_common(20)],
            "entry_points": entry_points,
            "most_referenced_symbols": key_symbols,
            "largest_types": [
                {
                    "name": r["qualified_name"],
                    "kind": r["kind"],
                    "members": r["members"],
                    "location": f"{r['path']}:{r['start_line']}",
                    "chunk_id": r["uid"],
                }
                for r in containers
            ],
        }
        if readme:
            out["readme_intro"] = truncate(readme["content"], 1500)
        notes = self.store.list_notes(25)
        if notes:
            out["knowledge_notes"] = [
                {"id": n["id"], "title": n["title"], "path": n["path"], "tags": json.loads(n["tags"])} for n in notes
            ]
        return out

    # ------------------------------------------------------------------ notes

    def _file_changed(self, path: str) -> bool:
        row = self.store.get_file(path)
        if row is None:
            return True
        try:
            info = (self.settings.repo_root / path).stat()
        except OSError:
            return True
        return info.st_size != row["size"] or info.st_mtime_ns != row["mtime_ns"]

    def _anchor_for(self, path: str | None, symbol: str | None) -> tuple[str | None, str | None, str | None, list[str]]:
        """(path, symbol, anchor hash, warnings) for a note."""
        warnings: list[str] = []
        if path:
            path, _ = self._resolve_repo_path(path)
        if symbol:
            rows = self.relations.definitions(symbol)
            if path:
                rows = [r for r in rows if r["path"] == path] or rows
            if rows:
                row = rows[0]
                return row["path"], symbol, f"chunk:{row['text_hash']}", warnings
            warnings.append(f"Symbol {symbol!r} is not in the index; the note is saved without a code anchor.")
        if path:
            file_row = self.store.get_file(path)
            if file_row is not None:
                return path, symbol, f"file:{file_row['content_hash']}", warnings
            warnings.append(f"{path} is not indexed; staleness cannot be tracked for this note.")
        return path, symbol, None, warnings

    def _staleness(self, note) -> tuple[bool, str | None]:
        anchor = note["anchor_hash"]
        if not anchor:
            return False, None
        kind, _, digest = anchor.partition(":")
        if kind == "file":
            row = self.store.get_file(note["path"])
            if row is None:
                return True, "the file is no longer in the index"
            if row["content_hash"] != digest:
                return True, "the file changed since this note was written"
            return False, None
        rows = [r for r in self.relations.definitions(note["symbol"]) if not note["path"] or r["path"] == note["path"]]
        if not rows:
            return True, "the symbol no longer exists at its recorded location"
        if all(r["text_hash"] != digest for r in rows):
            return True, "the symbol's code changed since this note was written"
        return False, None

    def _note_view(self, note, score: float | None = None) -> dict[str, Any]:
        stale, reason = self._staleness(note)
        view: dict[str, Any] = {
            "id": note["id"],
            "title": note["title"],
            "content": note["body"],
            "tags": json.loads(note["tags"]),
            "path": note["path"],
            "symbol": note["symbol"],
            "author": note["author"],
            "created_at": _iso(note["created_at"]),
            "updated_at": _iso(note["updated_at"]),
            "stale": stale,
        }
        if reason:
            view["stale_reason"] = reason + "; verify it and call update_note to refresh"
        if score is not None:
            view["score"] = round(score, 5)
        return view

    def _embed_note(self, title: str, body: str) -> tuple[bytes | None, str | None]:
        try:
            embedder = self.embedders.get()
            return to_blob(embedder.embed_documents([f"{title}\n{body}"])[0]), embedder.name
        except EmbeddingError as exc:
            log.warning("note saved without embedding: %s", exc)
            return None, None

    def add_note(
        self,
        title: str,
        content: str,
        *,
        tags: list[str] | None = None,
        path: str | None = None,
        symbol: str | None = None,
        author: str = "assistant",
    ) -> dict[str, Any]:
        title, content = (title or "").strip(), (content or "").strip()
        if not title or not content:
            raise CodeContextError("A note needs both a title and content.")
        clean_tags = sorted({t.strip().lower() for t in (tags or []) if t and t.strip()})
        path, symbol, anchor, warnings = self._anchor_for(path, (symbol or "").strip() or None)
        blob, model = self._embed_note(title, content)
        note_id = self.store.add_note(
            title=title, body=content, tags=clean_tags, path=path, symbol=symbol, anchor_hash=anchor,
            author=author, embedding=blob, embedding_model=model,
        )  # fmt: skip
        view = self._note_view(self.store.get_note(note_id))
        if warnings:
            view["warnings"] = warnings
        return view

    def update_note(
        self,
        note_id: int,
        *,
        title: str | None = None,
        content: str | None = None,
        tags: list[str] | None = None,
    ) -> dict[str, Any]:
        note = self.store.get_note(note_id)
        fields: dict[str, Any] = {}
        if title is not None and title.strip():
            fields["title"] = title.strip()
        if content is not None and content.strip():
            fields["body"] = content.strip()
        if tags is not None:
            fields["tags"] = json.dumps(sorted({t.strip().lower() for t in tags if t.strip()}))
        _, _, anchor, _ = self._anchor_for(note["path"], note["symbol"])
        fields["anchor_hash"] = anchor  # updating a note re-verifies it against the current code
        blob, model = self._embed_note(fields.get("title", note["title"]), fields.get("body", note["body"]))
        fields["embedding"], fields["embedding_model"] = blob, model
        self.store.update_note(note_id, fields)
        return self._note_view(self.store.get_note(note_id))

    def delete_note(self, note_id: int) -> dict[str, Any]:
        self.store.delete_note(note_id)
        return {"deleted": note_id}

    def list_notes(self, *, tag: str | None = None, path: str | None = None, limit: int = 50) -> dict[str, Any]:
        notes = self.store.list_notes(500)
        if tag:
            notes = [n for n in notes if tag.lower() in json.loads(n["tags"])]
        if path:
            notes = [n for n in notes if n["path"] and (n["path"] == path or n["path"].startswith(path.rstrip("/") + "/"))]
        views = [self._note_view(n) for n in notes[:limit]]
        return {"count": len(views), "notes": views}

    def search_notes(self, query: str, *, limit: int = 10) -> dict[str, Any]:
        if not (query or "").strip():
            raise CodeContextError("The search query is empty.")
        scored = self.search_engine.search_notes(query, limit=limit)
        notes = []
        for note_id, score in scored:
            try:
                notes.append(self._note_view(self.store.get_note(note_id), score))
            except NotFoundError:
                continue
        return {"query": query, "count": len(notes), "notes": notes}

    def _notes_for(self, query: str, paths: list[str]) -> list[dict[str, Any]]:
        out: dict[int, dict[str, Any]] = {}
        try:
            for note_id, score in self.search_engine.search_notes(query, limit=3):
                out[note_id] = self._note_view(self.store.get_note(note_id), score)
            for note in self.store.notes_for_paths(sorted(set(paths))[:20]):
                if note["id"] not in out and len(out) < 8:
                    out[note["id"]] = self._note_view(note)
        except CodeContextError as exc:
            log.warning("could not attach notes: %s", exc)
        return list(out.values())


class ContextRegistry:
    """Holds the active ``CodeContext`` so the server can switch repositories at runtime."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ctx: CodeContext | None = None

    @property
    def current(self) -> CodeContext | None:
        return self._ctx

    def set(self, ctx: CodeContext) -> CodeContext:
        with self._lock:
            old, self._ctx = self._ctx, ctx
        if old is not None and old is not ctx:
            old.close()
        return ctx


def wait_for(ctx: CodeContext, timeout: float) -> bool:
    """Wait up to ``timeout`` seconds for a background run; True if it finished."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not ctx.indexer.running and not (ctx._background and ctx._background.is_alive()):
            return True
        time.sleep(0.1)
    return False


__all__ = ["CodeContext", "ContextRegistry", "PathFilter", "wait_for"]
