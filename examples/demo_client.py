"""Demonstrates an AI assistant using the Code Context MCP server over stdio.

Session 1 orients itself in an unfamiliar repository, gathers context for a
task, follows relationships and saves what it learned. Session 2 is a fresh
server process (a new chat) that retrieves that knowledge instead of
rediscovering it.

    python examples/demo_client.py [REPO] [--embedder hash]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import textwrap
from pathlib import Path

from mcp import Client, StdioServerParameters

ROOT = Path(__file__).resolve().parent.parent


def banner(text: str) -> None:
    print(f"\n\033[1;36m━━ {text} {'━' * max(0, 70 - len(text))}\033[0m")


def step(tool: str, args: dict) -> None:
    shown = ", ".join(f"{k}={v!r}" for k, v in args.items())
    print(f"\n\033[1m→ {tool}({shown})\033[0m")


async def call(client: Client, tool: str, **args):
    step(tool, args)
    result = await client.call_tool(tool, args)
    if result.is_error:
        print(f"  \033[31merror: {result.content[0].text}\033[0m")
        return None
    return result.structured_content


def server_params(repo: str, embedder: str | None) -> StdioServerParameters:
    args = ["-m", "code_context_mcp", "serve", repo, "--no-watch", "--no-auto-index"]
    if embedder:
        args += ["--embedder", embedder]
    return StdioServerParameters(command=sys.executable, args=args)


async def session_one(repo: str, embedder: str | None) -> None:
    banner("Session 1: an assistant meets the repository")
    async with Client(server_params(repo, embedder), read_timeout_seconds=900) as client:
        tools = (await client.list_tools()).tools
        print(f"Server exposes {len(tools)} tools: {', '.join(t.name for t in tools)}")

        report = await call(client, "index_repository", wait_seconds=600)
        if report:
            print("  " + report.get("summary", json.dumps(report.get("progress"))))

        overview = await call(client, "repository_overview")
        if overview:
            langs = ", ".join(f"{l['language']} ({l['files']})" for l in overview["languages"][:6])
            print(f"  {overview['files']} files, {overview['chunks']} chunks; languages: {langs}")
            print(f"  entry points: {', '.join(overview['entry_points'][:6])}")
            print("  most referenced symbols:")
            for s in overview["most_referenced_symbols"][:5]:
                print(f"    {s['name']:<36} {s['location']}  ({s['referenced_by_chunks']} callers)")

        task = "how does hybrid search combine semantic and keyword results"
        found = await call(client, "search_code", query=task, limit=5)
        if not found:
            return
        for i, r in enumerate(found["results"], 1):
            print(f"  {i}. {r['location']:<48} {r['kind']:<8} {r['qualified_name']}  [{'+'.join(r['matched_by'])}]")
        for w in found.get("warnings", []):
            print(f"  \033[33mwarning: {w}\033[0m")

        top = found["results"][0]
        code = await call(client, "get_code", chunk_id=top["chunk_id"])
        if code:
            body = "\n".join(code["content"].split("\n")[:14])
            print(textwrap.indent(body, "  │ ") + "\n  │ …")

        related = await call(client, "get_related", chunk_id=top["chunk_id"])
        if related:
            calls = [c["name"] + " → " + c["targets"][0]["location"] for c in related["calls"][:6]]
            callers = [c["qualified_name"] + " @ " + c["location"] for c in related["called_by"][:4]]
            print("  calls:     " + ("\n             ".join(calls) or "-"))
            print("  called by: " + ("\n             ".join(callers) or "-"))
            if related.get("external_calls"):
                print("  external:  " + ", ".join(related["external_calls"][:8]))

        title = "How hybrid ranking works"
        content = (
            f"{top['qualified_name']} ({top['location']}) fuses the semantic and keyword rankings with "
            "Reciprocal Rank Fusion (k=60), adds a bonus for exact symbol-name matches and slightly "
            "discounts module-level glue chunks."
        )
        existing = await call(client, "list_notes", tag="search")
        previous = next((n for n in (existing or {}).get("notes", []) if n["title"] == title), None)
        if previous:
            note = await call(client, "update_note", note_id=previous["id"], content=content)
            verb = "updated"
        else:
            note = await call(
                client, "save_note", title=title, content=content, tags=["search", "architecture"],
                symbol=top["qualified_name"],
            )  # fmt: skip
            verb = "saved"
        if note:
            print(f"  {verb} note #{note['id']} linked to {note['path']} / {note['symbol']}")


async def session_two(repo: str, embedder: str | None) -> None:
    banner("Session 2: a new chat, knowledge is already there")
    async with Client(server_params(repo, embedder), read_timeout_seconds=600) as client:
        status = await call(client, "index_status")
        if status:
            fresh = status.get("freshness", {})
            print(f"  state={status['state']}  chunks={status['stats']['chunks']}  notes={status['stats']['notes']}  "
                  f"up_to_date={fresh.get('up_to_date')}")

        notes = await call(client, "search_notes", query="ranking of search results")
        for n in (notes or {}).get("notes", []):
            print(f"  note #{n['id']} {n['title']!r} stale={n['stale']}\n    {n['content'][:160]}…")

        ctx = await call(client, "get_context", query="change how search results are ranked", limit=4)
        if ctx:
            for p in ctx["primary"]:
                rel = p["relationships"]
                print(f"  {p['location']:<48} {p['qualified_name']}  calls={len(rel['calls'])} callers={rel['called_by_total']}")
            for n in ctx.get("notes", []):
                print(f"  attached note: #{n['id']} {n['title']}")


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("repo", nargs="?", default=str(ROOT))
    parser.add_argument("--embedder", choices=["auto", "fastembed", "hash", "openai"])
    args = parser.parse_args()
    await session_one(args.repo, args.embedder)
    await session_two(args.repo, args.embedder)


if __name__ == "__main__":
    asyncio.run(main())
