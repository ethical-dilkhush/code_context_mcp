"""Command-line interface: ``code-context <command>``."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from typing import Any

from . import __version__
from .config import ENV_REPO, load_settings
from .errors import CodeContextError

_COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def _c(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _COLOR else text


def bold(text: str) -> str:
    return _c(text, "1")


def dim(text: str) -> str:
    return _c(text, "2")


def cyan(text: str) -> str:
    return _c(text, "36")


def yellow(text: str) -> str:
    return _c(text, "33")


def red(text: str) -> str:
    return _c(text, "31")


def green(text: str) -> str:
    return _c(text, "32")


def _indent(text: str, prefix: str = "    ") -> str:
    return "\n".join(prefix + line for line in text.split("\n"))


def _context(args: argparse.Namespace):
    from .service import CodeContext

    repo = getattr(args, "repo", None) or os.environ.get(ENV_REPO) or os.getcwd()
    settings = load_settings(repo, db_path=getattr(args, "db", None), embedder=getattr(args, "embedder", None))
    return CodeContext(settings)


def _emit(args: argparse.Namespace, data: Any, render) -> None:
    if getattr(args, "json", False):
        print(json.dumps(data, indent=2, default=str))
    else:
        render(data)


# ---------------------------------------------------------------------------- renderers


def _render_report(data: dict) -> None:
    color = {"ok": green, "partial": yellow, "failed": red}.get(data.get("status", ""), str)
    print(color(data["summary"]))
    if data.get("skipped_during_scan"):
        skipped = ", ".join(f"{k}={v}" for k, v in data["skipped_during_scan"].items())
        print(dim(f"  skipped while scanning: {skipped}"))
    if data.get("embedder"):
        print(dim(f"  embedder: {data['embedder']}"))
    for warning in data.get("warnings", []):
        print(yellow(f"  warning: {warning}"))
    for error in data.get("errors", []):
        where = f"{error['path']}: " if error.get("path") else ""
        print(red(f"  error: {where}{error['error']}"))


def _render_status(data: dict) -> None:
    print(f"{bold('Repository')}  {data['repo_root']}")
    print(f"{bold('Database')}    {data['database']}")
    print(f"{bold('State')}       {data['state']}")
    emb = data["embedder"]
    print(f"{bold('Embedder')}    {emb.get('active') or emb['configured']}" + (yellow(f"  ({emb['warning']})") if emb.get("warning") else ""))
    print(f"{bold('Indexed at')}  {data.get('last_indexed_at') or 'never'}")
    stats = data["stats"]
    files = ", ".join(f"{k}: {v}" for k, v in stats["files_by_status"].items()) or "none"
    print(f"{bold('Files')}       {files}")
    print(f"{bold('Chunks')}      {stats['chunks']} ({stats['chunks_without_embedding']} without embedding)")
    print(f"{bold('Notes')}       {stats['notes']}")
    if stats["languages"]:
        print(bold("Languages"))
        for lang in stats["languages"]:
            print(f"  {lang['language']:<12} {lang['files']:>5} files {lang['chunks']:>7} chunks")
    if "progress" in data and data["state"] == "indexing":
        p = data["progress"]
        print(yellow(f"Indexing: {p['phase']} {p['files_done']}/{p['files_total']} files, {p['chunks_embedded']}/{p['chunks_to_embed']} embedded"))
    fresh = data.get("freshness")
    if fresh and "error" not in fresh:
        if fresh["up_to_date"]:
            print(green("Index is up to date with the working tree."))
        else:
            print(yellow(f"Out of date: {fresh['new_files']} new, {fresh['changed_files']} changed, {fresh['deleted_files']} deleted file(s). Run `code-context index`."))
    for issue in data.get("files_with_issues", [])[:10]:
        print(dim(f"  {issue['status']:<8} {issue['path']}: {issue['issue']}"))


def _render_search(data: dict) -> None:
    print(dim(f"{data['result_count']} result(s) for {data['query']!r} [{data['mode']}, embedder: {data.get('embedder') or 'n/a'}]"))
    for i, r in enumerate(data["results"], 1):
        print()
        print(f"{bold(str(i) + '.')} {cyan(r['location'])}  {r['kind']} {bold(r['qualified_name'])}  "
              + dim(f"score {r['score']} via {'+'.join(r['matched_by'])}  id {r['chunk_id']}"))
        if r.get("signature"):
            print(_indent(r["signature"], "   "))
        if r.get("docstring"):
            print(dim(_indent(r["docstring"].split("\n")[0], "   ")))
        if r.get("preview"):
            print(dim(_indent(r["preview"], "   │ ")))
    for note in data.get("notes", []):
        flag = yellow(" [stale]") if note["stale"] else ""
        print(f"\n{bold('note #' + str(note['id']))} {note['title']}{flag}")
        print(_indent(note["content"], "   "))
    for warning in data.get("warnings", []):
        print(yellow(f"\nwarning: {warning}"))


def _render_chunk(data: dict) -> None:
    print(f"{cyan(data['location'])}  {data['kind']} {bold(data['qualified_name'])}  {dim(data['language'])}")
    if data.get("parent"):
        print(dim(f"in {data['parent']['qualified_name']}"))
    if data.get("file_changed_since_index"):
        print(yellow("The file changed since it was indexed; run `code-context index`."))
    print()
    start = data["start_line"]
    for offset, line in enumerate(data["content"].split("\n")):
        print(dim(f"{start + offset:>5} │ ") + line)
    for note in data.get("notes", []):
        print(f"\n{bold('note #' + str(note['id']))} {note['title']}")


def _render_related(data: dict) -> None:
    chunk = data["chunk"]
    print(f"{bold(chunk['qualified_name'])} ({chunk['kind']}) at {cyan(chunk['location'])}")

    def edges(title: str, items: list) -> None:
        if items:
            print(f"\n{bold(title)}")
            for e in items:
                print(f"  {e['qualified_name']:<40} {cyan(e['location'])} {dim(e['confidence'])}")

    if data.get("parent"):
        edges("Defined in", [data["parent"]])
    edges("Members", data.get("members", []))
    if data.get("calls"):
        print(f"\n{bold('Calls')}")
        for call in data["calls"]:
            best = call["targets"][0]
            more = dim(f" (+{call['candidates'] - 1} other candidates)") if call["candidates"] > 1 else ""
            print(f"  {call['name']:<40} {cyan(best['location'])} {dim(best['confidence'])}{more}")
    if data.get("external_calls"):
        print(f"\n{bold('External / unresolved calls')}\n  " + ", ".join(data["external_calls"]))
    edges("Called by", data.get("called_by", []))
    for base in data.get("bases", []):
        target = base["targets"][0]["location"] if base["targets"] else dim("(not in repo)")
        print(f"\n{bold('Base')} {base['name']} {cyan(str(target))}")
    edges("Subclasses / implementations", data.get("subclasses", []))
    deps = data.get("file_dependencies", {})
    if deps.get("internal"):
        print(f"\n{bold('File imports')}\n  " + "\n  ".join(deps["internal"]))
    if deps.get("imported_by"):
        print(f"\n{bold('File imported by')}\n  " + "\n  ".join(deps["imported_by"]))
    if data.get("call_graph"):
        print(f"\n{bold('Call graph')} ({len(data['call_graph']['nodes'])} nodes)")
        for e in data["call_graph"]["edges"]:
            print(dim(f"  {e['from']} -> {e['to']}"))


def _render_outline(data: dict) -> None:
    print(f"{bold(data['path'])} ({data['language']}, {data['lines']} lines, {data['parse_strategy']})")
    if data.get("issues"):
        print(yellow(f"  {data['issues']}"))
    for s in data["symbols"]:
        pad = "  " * (s["depth"] + 1)
        print(f"{pad}{s['kind']:<11} {bold(s['name'])} {dim(s['lines'])}")
    if data["imports"]:
        print(bold("Imports"))
        for imp in data["imports"]:
            target = ", ".join(imp["resolves_to"]) or dim("external")
            print(f"  {imp['module']} -> {target}")
    if data["imported_by"]:
        print(bold("Imported by"))
        for imp in data["imported_by"]:
            print(f"  {imp['path']}:{imp['line']}")


def _render_symbols(data: dict) -> None:
    print(dim(f"{data['match_count']} definition(s) of {data['symbol']!r}"))
    for m in data["matches"]:
        print(f"  {cyan(m['location'])}  {m['kind']} {bold(m['qualified_name'])}  {dim(m['chunk_id'])}")
        if m.get("signature"):
            print(dim(f"      {m['signature']}"))
    if data.get("hint"):
        print(yellow(data["hint"]))


def _render_notes(data: dict) -> None:
    notes = data["notes"] if "notes" in data else [data]
    if not notes:
        print(dim("No notes."))
    for n in notes:
        flag = yellow(f" [stale: {n.get('stale_reason', '')}]") if n.get("stale") else ""
        anchor = " ".join(x for x in (n.get("path") or "", n.get("symbol") or "") if x)
        print(f"{bold('#' + str(n['id']))} {n['title']} {dim(anchor)} {dim(','.join(n['tags']))}{flag}")
        print(_indent(n["content"], "    "))
        for w in n.get("warnings", []):
            print(yellow(f"    warning: {w}"))


def _render_json(data: Any) -> None:
    print(json.dumps(data, indent=2, default=str))


# ---------------------------------------------------------------------------- commands


def cmd_index(args):
    ctx = _context(args)
    try:
        report = ctx.index(full=args.full, trigger="cli")
        _emit(args, report, _render_report)
        if args.watch:
            from .watcher import RepoWatcher

            watcher = RepoWatcher(ctx)
            watcher.start()
            print(dim("Watching for changes (Ctrl-C to stop)…"))
            try:
                while True:
                    time.sleep(1)
            except KeyboardInterrupt:
                watcher.stop()
        return 0 if report["status"] != "failed" else 1
    finally:
        ctx.close()


def cmd_status(args):
    ctx = _context(args)
    try:
        _emit(args, ctx.status(), _render_status)
    finally:
        ctx.close()
    return 0


def cmd_search(args):
    ctx = _context(args)
    try:
        data = ctx.search(
            " ".join(args.query), mode=args.mode, limit=args.limit, language=args.language,
            kind=args.kind, path=args.path, preview_lines=args.preview,
        )  # fmt: skip
        _emit(args, data, _render_search)
    finally:
        ctx.close()
    return 0


def cmd_context(args):
    ctx = _context(args)
    try:
        _emit(args, ctx.context(" ".join(args.query), limit=args.limit), _render_json)
    finally:
        ctx.close()
    return 0


def cmd_show(args):
    ctx = _context(args)
    try:
        _emit(args, ctx.get_chunk(args.chunk_id, context_lines=args.context), _render_chunk)
    finally:
        ctx.close()
    return 0


def cmd_related(args):
    ctx = _context(args)
    try:
        chunk_id = args.target if not args.symbol else None
        symbol = args.target if args.symbol else None
        _emit(args, ctx.related(chunk_id=chunk_id, symbol=symbol, depth=args.depth), _render_related)
    finally:
        ctx.close()
    return 0


def cmd_outline(args):
    ctx = _context(args)
    try:
        _emit(args, ctx.outline(args.path), _render_outline)
    finally:
        ctx.close()
    return 0


def cmd_symbol(args):
    ctx = _context(args)
    try:
        _emit(args, ctx.find_symbol(args.name, kind=args.kind), _render_symbols)
    finally:
        ctx.close()
    return 0


def cmd_overview(args):
    ctx = _context(args)
    try:
        _emit(args, ctx.overview(), _render_json)
    finally:
        ctx.close()
    return 0


def cmd_notes(args):
    ctx = _context(args)
    try:
        if args.notes_cmd == "add":
            data = ctx.add_note(args.title, args.content, tags=args.tag, path=args.path, symbol=args.symbol, author="user")
        elif args.notes_cmd == "search":
            data = ctx.search_notes(" ".join(args.query))
        elif args.notes_cmd == "delete":
            data = ctx.delete_note(args.id)
            print(f"Deleted note #{args.id}") if not args.json else print(json.dumps(data))
            return 0
        else:
            data = ctx.list_notes(tag=args.tag_filter, path=args.path_filter)
        _emit(args, data, _render_notes)
    finally:
        ctx.close()
    return 0


def cmd_serve(args):
    from .server import run

    logging.basicConfig(
        level=logging.INFO if not args.verbose else logging.DEBUG,
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    run(
        args.repo or os.environ.get(ENV_REPO),
        transport=args.transport,
        host=args.host,
        port=args.port,
        db_path=args.db,
        embedder=args.embedder,
        watch=not args.no_watch,
        auto_index=not args.no_auto_index,
    )
    return 0


# ---------------------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-r", "--repo", help=f"repository root (default: ${ENV_REPO} or the current directory)")
    common.add_argument("--db", help="index database path (default: ~/.code-context/indexes/<repo>.db)")
    common.add_argument("--embedder", choices=["auto", "fastembed", "hash", "openai"], help="embedding backend")
    common.add_argument("--json", action="store_true", help="print raw JSON")

    parser = argparse.ArgumentParser(prog="code-context", description="Code Context MCP: index, search and serve a codebase.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("index", parents=[common], help="index or update the repository")
    p.add_argument("path", nargs="?", help="repository root (overrides --repo)")
    p.add_argument("--full", action="store_true", help="re-parse every file")
    p.add_argument("--watch", action="store_true", help="keep running and re-index on changes")
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("status", parents=[common], help="show index status and health")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("search", parents=[common], help="search the code")
    p.add_argument("query", nargs="+")
    p.add_argument("-m", "--mode", default="hybrid", choices=["hybrid", "semantic", "keyword"])
    p.add_argument("-n", "--limit", type=int, default=8)
    p.add_argument("-l", "--language")
    p.add_argument("-k", "--kind")
    p.add_argument("-p", "--path", help="path glob or substring filter")
    p.add_argument("--preview", type=int, default=6, help="preview lines per result")
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("context", parents=[common], help="task context bundle (JSON), as returned to assistants")
    p.add_argument("query", nargs="+")
    p.add_argument("-n", "--limit", type=int, default=6)
    p.set_defaults(func=cmd_context)

    p = sub.add_parser("show", parents=[common], help="full source of a chunk")
    p.add_argument("chunk_id")
    p.add_argument("-C", "--context", type=int, default=0, help="surrounding lines")
    p.set_defaults(func=cmd_show)

    p = sub.add_parser("related", parents=[common], help="calls, callers, inheritance and imports of a chunk")
    p.add_argument("target", help="chunk id, or a symbol name with --symbol")
    p.add_argument("-s", "--symbol", action="store_true", help="treat target as a symbol name")
    p.add_argument("-d", "--depth", type=int, default=1)
    p.set_defaults(func=cmd_related)

    p = sub.add_parser("outline", parents=[common], help="symbols and imports of a file")
    p.add_argument("path")
    p.set_defaults(func=cmd_outline)

    p = sub.add_parser("symbol", parents=[common], help="find a definition by name")
    p.add_argument("name")
    p.add_argument("-k", "--kind")
    p.set_defaults(func=cmd_symbol)

    p = sub.add_parser("overview", parents=[common], help="repository overview (JSON)")
    p.set_defaults(func=cmd_overview)

    p = sub.add_parser("notes", parents=[common], help="knowledge notes")
    notes = p.add_subparsers(dest="notes_cmd")
    n = notes.add_parser("add", parents=[common])
    n.add_argument("title")
    n.add_argument("content")
    n.add_argument("-t", "--tag", action="append")
    n.add_argument("--path")
    n.add_argument("--symbol")
    n = notes.add_parser("list", parents=[common])
    n.add_argument("-t", "--tag", dest="tag_filter")
    n.add_argument("--path", dest="path_filter")
    n = notes.add_parser("search", parents=[common])
    n.add_argument("query", nargs="+")
    n = notes.add_parser("delete", parents=[common])
    n.add_argument("id", type=int)
    p.set_defaults(func=cmd_notes, notes_cmd="list", tag_filter=None, path_filter=None)

    p = sub.add_parser("serve", parents=[common], help="run the MCP server")
    p.add_argument("path", nargs="?", help="repository root (overrides --repo)")
    p.add_argument("--transport", default="stdio", choices=["stdio", "http"])
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-watch", action="store_true", help="do not re-index on file changes")
    p.add_argument("--no-auto-index", action="store_true", help="do not index on startup")
    p.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(func=cmd_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "path", None) and args.command in ("index", "serve"):
        args.repo = args.path
    if args.command != "serve":
        logging.basicConfig(level=logging.WARNING, stream=sys.stderr, format="%(levelname)s: %(message)s")
    try:
        return args.func(args)
    except CodeContextError as exc:
        print(red(f"error: {exc}"), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
