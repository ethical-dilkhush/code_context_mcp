"""MCP-level tests through an in-memory client, exactly as an AI assistant sees the tools."""

from __future__ import annotations

import asyncio
import json
import sqlite3

import pytest
from mcp import Client

from code_context_mcp.config import load_settings
from code_context_mcp.errors import StoreError
from code_context_mcp.server import create_server
from code_context_mcp.store import Store


def run(coro):
    return asyncio.run(coro)


@pytest.fixture
def server(polyglot):
    mcp, state = create_server(str(polyglot), embedder="hash", watch=False, auto_index=False)
    yield mcp
    state.shutdown()


async def call(client, tool, /, **args):
    return await client.call_tool(tool, args)


def test_tools_are_listed(server):
    async def go():
        async with Client(server) as client:
            tools = {t.name: t for t in (await client.list_tools()).tools}
            assert {
                "index_repository", "index_status", "search_code", "get_context", "find_symbol", "get_code",
                "read_file", "get_file_outline", "get_related", "get_call_graph", "repository_overview",
                "save_note", "search_notes", "list_notes", "update_note", "delete_note",
            } <= set(tools)  # fmt: skip
            assert tools["search_code"].annotations.read_only_hint is True
            assert "query" in tools["search_code"].input_schema["properties"]

    run(go())


def test_assistant_workflow(server):
    async def go():
        async with Client(server) as client:
            r = await call(client, "search_code", query="anything")
            assert r.is_error and "index_repository" in r.content[0].text

            r = await call(client, "index_repository", wait_seconds=60)
            assert not r.is_error and r.structured_content["status"] == "ok"

            r = await call(client, "repository_overview")
            overview = r.structured_content
            assert overview["files"] == 17 and overview["most_referenced_symbols"]

            r = await call(client, "search_code", query="register an event handler", limit=5)
            results = r.structured_content["results"]
            assert results and all("chunk_id" in x and "location" in x for x in results)

            chunk_id = next(x["chunk_id"] for x in results if x["qualified_name"] == "EventBus.on")
            r = await call(client, "get_code", chunk_id=chunk_id)
            assert "this.handlers.set" in r.structured_content["content"]

            r = await call(client, "get_related", symbol="createStore")
            assert [c["qualified_name"] for c in r.structured_content["called_by"]] == ["Legacy.run"]

            r = await call(client, "get_context", query="how is an invoice total computed")
            ctx = r.structured_content
            assert ctx["primary"] and "content" in ctx["primary"][0]

            r = await call(client, "save_note", title="Billing", content="Invoice.total delegates to compute.", symbol="total")
            note_id = r.structured_content["id"]
            r = await call(client, "search_notes", query="invoice totals")
            assert r.structured_content["notes"][0]["id"] == note_id

            r = await call(client, "get_file_outline", path="billing.rb")
            assert any(s["name"] == "Billing.Invoice.total" for s in r.structured_content["symbols"])

            r = await call(client, "index_status")
            assert r.structured_content["state"] == "ready"

            resource = await client.read_resource("codecontext://notes")
            assert json.loads(resource.contents[0].text)["count"] == 1

            r = await call(client, "get_code", chunk_id="missing")
            assert r.is_error and "No chunk" in r.content[0].text

    run(go())


def test_server_without_repository_explains_how_to_configure(tmp_path, polyglot):
    mcp, state = create_server(None, embedder="hash", watch=False, auto_index=False)

    async def go():
        async with Client(mcp) as client:
            r = await call(client, "index_status")
            assert r.is_error and "No repository is configured" in r.content[0].text
            r = await call(client, "index_repository", path=str(polyglot), wait_seconds=60)
            assert not r.is_error, r.content
            r = await call(client, "find_symbol", name="NewServer")
            assert r.structured_content["matches"][0]["path"] == "server.go"
            r = await call(client, "index_repository", path=str(tmp_path / "missing"))
            assert r.is_error and "does not exist" in r.content[0].text

    try:
        run(go())
    finally:
        state.shutdown()


def test_corrupt_database_gives_actionable_error(tmp_path, polyglot):
    db = tmp_path / "bad.db"
    db.write_bytes(b"this is not a sqlite database" * 100)
    with pytest.raises(StoreError, match="delete it and re-index|Database error"):
        Store(db)


def test_store_errors_are_wrapped(tmp_path):
    store = Store(tmp_path / "ok.db")
    with pytest.raises(StoreError, match="Database error"):
        store.query("SELECT * FROM no_such_table")
    store.close()
    assert isinstance(sqlite3.connect(tmp_path / "ok.db"), sqlite3.Connection)


def test_settings_validation(tmp_path):
    from code_context_mcp.errors import ConfigError

    with pytest.raises(ConfigError, match="No repository configured"):
        load_settings(None)
    with pytest.raises(ConfigError, match="Unknown embedder"):
        load_settings(tmp_path, embedder="magic")
    (tmp_path / ".codecontext.toml").write_text("exclude = 'not-a-list'\n")
    with pytest.raises(ConfigError, match="exclude"):
        load_settings(tmp_path)
