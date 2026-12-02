"""The MCP server: code-context tools, resources and a prompt for AI assistants."""

from __future__ import annotations

import functools
import json
import logging
from typing import Any, Callable, TypeVar

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from . import __version__
from .config import load_settings
from .errors import CodeContextError
from .service import CodeContext, ContextRegistry, wait_for
from .watcher import RepoWatcher

log = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])

INSTRUCTIONS = """\
Code Context: a persistent, searchable index of one source repository.

Start of a session: call repository_overview (layout, entry points, key symbols,
saved notes), then get_context with a description of your task. It returns the
most relevant code with its relationships and any notes from earlier sessions.

Searching: search_code ranks results with hybrid search (semantic embeddings
plus BM25 keywords) and takes natural-language or identifier queries.
find_symbol looks up a definition by name. Every result has a chunk_id: pass it
to get_code for the full source or to get_related / get_call_graph to follow
calls, callers, inheritance, members and imports. read_file and
get_file_outline work on paths.

Memory: when you learn something non-obvious (architecture, conventions,
gotchas, where a feature lives), record it with save_note, linked to a path or
symbol if possible. Notes come back in later searches and are flagged stale when
the code they describe changes; refresh them with update_note.

The index updates itself when files change. index_status reports progress and
problems, and index_repository forces a re-scan or switches repositories.
"""

READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)
WRITES_INDEX = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=False)
WRITES_NOTES = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=False, open_world_hint=False)
DELETES = ToolAnnotations(read_only_hint=False, destructive_hint=True, idempotent_hint=True, open_world_hint=False)


class ServerState:
    def __init__(self, *, watch: bool, auto_index: bool) -> None:
        self.registry = ContextRegistry()
        self.watch = watch
        self.auto_index = auto_index
        self.watcher: RepoWatcher | None = None

    def activate(self, ctx: CodeContext, *, start_index: bool) -> CodeContext:
        if self.watcher:
            self.watcher.stop()
            self.watcher = None
        self.registry.set(ctx)
        if start_index:
            ctx.index_in_background(trigger="startup")
        if self.watch:
            self.watcher = RepoWatcher(ctx)
            self.watcher.start()
        return ctx

    def ctx(self) -> CodeContext:
        ctx = self.registry.current
        if ctx is None:
            raise CodeContextError(
                "No repository is configured. Call index_repository with the absolute path of the repository, "
                "or start the server with `code-context serve /path/to/repo`."
            )
        return ctx

    def shutdown(self) -> None:
        if self.watcher:
            self.watcher.stop()
        if self.registry.current:
            self.registry.current.close()


def _tool_errors(fn: F) -> F:
    """Report anticipated failures verbatim and unexpected ones without a stack trace."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except ToolError:
            raise
        except CodeContextError as exc:
            raise ToolError(str(exc)) from exc
        except Exception as exc:
            log.exception("tool %s failed", fn.__name__)
            raise ToolError(f"Internal error in {fn.__name__}: {exc!r}") from exc

    return wrapper  # type: ignore[return-value]


def create_server(
    repo: str | None = None,
    *,
    db_path: str | None = None,
    embedder: str | None = None,
    watch: bool = True,
    auto_index: bool = True,
) -> tuple[MCPServer, ServerState]:
    state = ServerState(watch=watch, auto_index=auto_index)
    try:
        settings = load_settings(repo, db_path=db_path, embedder=embedder)
    except CodeContextError as exc:
        if repo:
            raise
        log.info("starting without a repository: %s", exc)
    else:
        state.activate(CodeContext(settings), start_index=auto_index)

    mcp = MCPServer("code-context", instructions=INSTRUCTIONS, version=__version__)

    # ------------------------------------------------------------------ indexing

    @mcp.tool(annotations=WRITES_INDEX)
    @_tool_errors
    def index_repository(
        path: str | None = None, full_rebuild: bool = False, wait_seconds: float = 90.0
    ) -> dict[str, Any]:
        """Index (or re-index) a local repository so it can be searched.

        Incremental: only new or changed files are parsed and embedded, deleted files are dropped.
        Pass `path` (absolute) to index a different repository and make it the active one.
        `full_rebuild` re-parses every file (embeddings of unchanged code are still reused).
        Waits up to `wait_seconds` for the run; if it is still going, returns progress and
        keeps indexing in the background (poll index_status).
        """
        current = state.registry.current
        if path and (current is None or str(current.settings.repo_root) != str(load_settings(path).repo_root)):
            ctx = state.activate(CodeContext(load_settings(path, embedder=embedder)), start_index=False)
        else:
            ctx = state.ctx()
        started = ctx.index_in_background(full=full_rebuild, trigger="tool")
        finished = wait_for(ctx, max(0.0, min(wait_seconds, 600.0)))
        if finished and ctx.indexer.last_report is not None:
            result = ctx._report_view(ctx.indexer.last_report)
            if not started:
                result["note"] = "An indexing run was already in progress; this is its result."
            return result
        return {
            "status": "running",
            "message": "Indexing continues in the background; call index_status to follow progress.",
            "progress": ctx.indexer.progress.as_dict(),
        }

    @mcp.tool(annotations=READ_ONLY)
    @_tool_errors
    def index_status() -> dict[str, Any]:
        """Indexing state and health: progress of a running index, file/chunk/embedding counts per
        language, files that failed or were skipped and why, recent runs, and whether files on disk
        changed since the last run."""
        return state.ctx().status()

    # ------------------------------------------------------------------ search

    @mcp.tool(annotations=READ_ONLY)
    @_tool_errors
    def search_code(
        query: str,
        mode: str = "hybrid",
        limit: int = 10,
        language: str | None = None,
        kind: str | None = None,
        path: str | None = None,
    ) -> dict[str, Any]:
        """Search the indexed code by meaning or keywords.

        `query`: natural language ("where are retries handled") or identifiers ("parse_config").
        `mode`: "hybrid" (default, semantic + keyword fused), "semantic" or "keyword".
        Filters: `language` (python, typescript, go, ...), `kind` (function, method, class, ...),
        `path` (glob like "src/**/*.py" or a substring like "api/").
        Each result has a chunk_id, file location, kind, signature, docstring, score, what matched,
        and a short preview. Notes saved earlier about the topic or files are attached.
        """
        return state.ctx().search(query, mode=mode, limit=limit, language=language, kind=kind, path=path)

    @mcp.tool(annotations=READ_ONLY)
    @_tool_errors
    def get_context(query: str, limit: int = 6, language: str | None = None, path: str | None = None) -> dict[str, Any]:
        """One-call context for a task: the top matching code with full source, what each piece calls
        and is called by, further relevant locations, and saved notes. Use this first when starting
        work on a feature or bug."""
        return state.ctx().context(query, limit=limit, language=language, path=path)

    @mcp.tool(annotations=READ_ONLY)
    @_tool_errors
    def find_symbol(name: str, kind: str | None = None, limit: int = 20) -> dict[str, Any]:
        """Find where a function, method, class or other symbol is defined. Accepts a plain name
        ("connect") or a qualified one ("Server.Start", "billing::Invoice")."""
        return state.ctx().find_symbol(name, kind=kind, limit=limit)

    # ------------------------------------------------------------------ retrieval

    @mcp.tool(annotations=READ_ONLY)
    @_tool_errors
    def get_code(chunk_id: str, context_lines: int = 0) -> dict[str, Any]:
        """Complete source of a search result (by chunk_id) with its metadata, enclosing type, members,
        and notes on its file. `context_lines` adds that many surrounding lines read live from disk."""
        return state.ctx().get_chunk(chunk_id, context_lines=max(0, min(context_lines, 200)))

    @mcp.tool(annotations=READ_ONLY)
    @_tool_errors
    def read_file(path: str, start_line: int | None = None, end_line: int | None = None) -> dict[str, Any]:
        """Read a file (or a line range) from the repository as it is on disk now. Paths are relative
        to the repository root; at most 2000 lines are returned per call."""
        return state.ctx().read_file(path, start_line=start_line, end_line=end_line)

    @mcp.tool(annotations=READ_ONLY)
    @_tool_errors
    def get_file_outline(path: str) -> dict[str, Any]:
        """Structure of one file: every class, function and method with line ranges, signatures and
        summaries, plus what the file imports and which files import it."""
        return state.ctx().outline(path)

    # ------------------------------------------------------------------ relationships

    @mcp.tool(annotations=READ_ONLY)
    @_tool_errors
    def get_related(chunk_id: str | None = None, symbol: str | None = None, depth: int = 1) -> dict[str, Any]:
        """Code connected to a chunk or symbol: what it calls, what calls it, base types and subclasses,
        enclosing type and members, and the files its file imports or is imported by. Each edge has a
        confidence (high: same or imported file, medium: same directory, low: name match only).
        `depth` > 1 adds a multi-level call graph."""
        return state.ctx().related(chunk_id=chunk_id, symbol=symbol, depth=depth)

    @mcp.tool(annotations=READ_ONLY)
    @_tool_errors
    def get_call_graph(
        chunk_id: str | None = None, symbol: str | None = None, direction: str = "out", depth: int = 2
    ) -> dict[str, Any]:
        """Multi-level call graph from a chunk or symbol. direction "out" follows what it calls,
        "in" follows its callers. Returns nodes (with locations) and edges, up to depth 4."""
        return state.ctx().call_graph(chunk_id=chunk_id, symbol=symbol, direction=direction, depth=depth)

    @mcp.tool(annotations=READ_ONLY)
    @_tool_errors
    def repository_overview() -> dict[str, Any]:
        """Orientation for a new session: languages, top-level layout, entry points, most referenced
        symbols, largest types, README introduction and the saved knowledge notes."""
        return state.ctx().overview()

    # ------------------------------------------------------------------ knowledge

    @mcp.tool(annotations=WRITES_NOTES)
    @_tool_errors
    def save_note(
        title: str,
        content: str,
        tags: list[str] | None = None,
        path: str | None = None,
        symbol: str | None = None,
    ) -> dict[str, Any]:
        """Save something you learned about the codebase so future sessions do not have to rediscover
        it: architecture, conventions, how a flow works, pitfalls, decisions. Link it to a `path`
        and/or `symbol` so it surfaces with related search results and is flagged stale when that
        code changes."""
        return state.ctx().add_note(title, content, tags=tags, path=path, symbol=symbol)

    @mcp.tool(annotations=READ_ONLY)
    @_tool_errors
    def search_notes(query: str, limit: int = 10) -> dict[str, Any]:
        """Search saved knowledge notes by meaning and keywords."""
        return state.ctx().search_notes(query, limit=limit)

    @mcp.tool(annotations=READ_ONLY)
    @_tool_errors
    def list_notes(tag: str | None = None, path: str | None = None, limit: int = 50) -> dict[str, Any]:
        """List saved notes, newest first, optionally filtered by tag or by path (file or directory)."""
        return state.ctx().list_notes(tag=tag, path=path, limit=limit)

    @mcp.tool(annotations=WRITES_NOTES)
    @_tool_errors
    def update_note(
        note_id: int, title: str | None = None, content: str | None = None, tags: list[str] | None = None
    ) -> dict[str, Any]:
        """Correct or extend a note. Updating also re-anchors it to the current code, clearing a stale flag."""
        return state.ctx().update_note(note_id, title=title, content=content, tags=tags)

    @mcp.tool(annotations=DELETES)
    @_tool_errors
    def delete_note(note_id: int) -> dict[str, Any]:
        """Delete a note that is wrong or no longer useful."""
        return state.ctx().delete_note(note_id)

    # ------------------------------------------------------------------ resources and prompts

    @mcp.resource("codecontext://overview", name="overview", mime_type="application/json")
    def overview_resource() -> str:
        """Repository overview (same as the repository_overview tool)."""
        try:
            return json.dumps(state.ctx().overview(), indent=2)
        except CodeContextError as exc:
            return json.dumps({"error": str(exc)})

    @mcp.resource("codecontext://status", name="status", mime_type="application/json")
    def status_resource() -> str:
        """Index status (same as the index_status tool)."""
        try:
            return json.dumps(state.ctx().status(check_freshness=False), indent=2)
        except CodeContextError as exc:
            return json.dumps({"error": str(exc)})

    @mcp.resource("codecontext://notes", name="notes", mime_type="application/json")
    def notes_resource() -> str:
        """All saved knowledge notes."""
        try:
            return json.dumps(state.ctx().list_notes(limit=500), indent=2)
        except CodeContextError as exc:
            return json.dumps({"error": str(exc)})

    @mcp.prompt()
    def explore_codebase(task: str) -> str:
        """Prime an assistant to use Code Context for a task."""
        return (
            f"I need to work on this task in the indexed repository:\n\n{task}\n\n"
            "Before editing anything:\n"
            "1. Call repository_overview to orient yourself.\n"
            "2. Call get_context with a description of the task; read the primary results and notes.\n"
            "3. Follow important symbols with get_related or get_call_graph, and fetch full source with get_code.\n"
            "4. Summarise the relevant files, symbols and data flow, then propose a plan.\n"
            "5. Save anything non-obvious you learned with save_note, linked to the path or symbol."
        )

    return mcp, state


def run(
    repo: str | None = None,
    *,
    transport: str = "stdio",
    host: str = "127.0.0.1",
    port: int = 8765,
    db_path: str | None = None,
    embedder: str | None = None,
    watch: bool = True,
    auto_index: bool = True,
) -> None:
    mcp, state = create_server(repo, db_path=db_path, embedder=embedder, watch=watch, auto_index=auto_index)
    try:
        if transport == "stdio":
            mcp.run("stdio")
        else:
            mcp.run("streamable-http", host=host, port=port)
    finally:
        state.shutdown()
