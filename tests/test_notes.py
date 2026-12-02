from __future__ import annotations

import pytest

from code_context_mcp.errors import CodeContextError, NotFoundError


@pytest.fixture
def ctx(polyglot, make_ctx):
    ctx = make_ctx(polyglot)
    ctx.index()
    return ctx


def test_notes_roundtrip_and_search(ctx):
    note = ctx.add_note(
        "Shapes are loaded asynchronously",
        "load_shapes awaits read_file and builds Circle objects from parsed radii.",
        tags=["Geometry", "io"],
        symbol="load_shapes",
    )
    assert note["path"] == "shapes.py" and note["tags"] == ["geometry", "io"] and not note["stale"]
    found = ctx.search_notes("how are circles loaded")
    assert found["notes"][0]["id"] == note["id"]
    # notes come back with code search results about the same topic or file
    results = ctx.search("load shapes")
    assert any(n["id"] == note["id"] for n in results["notes"])
    assert ctx.list_notes(tag="io")["count"] == 1
    assert ctx.list_notes(tag="nope")["count"] == 0


def test_notes_persist_across_sessions(polyglot, make_ctx, ctx):
    ctx.add_note("Persisted", "Notes live in the index database.", path="store.js")
    again = make_ctx(polyglot)
    assert [n["title"] for n in again.list_notes()["notes"]] == ["Persisted"]


def test_note_becomes_stale_when_code_changes(ctx, polyglot):
    note = ctx.add_note("Square helper", "square() multiplies x by itself.", symbol="square")
    unrelated = ctx.add_note("Store", "createStore keeps state in a closure.", path="store.js")
    path = polyglot / "shapes.py"
    path.write_text(path.read_text().replace("return x * x", "return x ** 2"))
    ctx.index()
    notes = {n["id"]: n for n in ctx.list_notes()["notes"]}
    assert notes[note["id"]]["stale"] and "changed" in notes[note["id"]]["stale_reason"]
    assert not notes[unrelated["id"]]["stale"]
    refreshed = ctx.update_note(note["id"], content="square() returns x ** 2.")
    assert not refreshed["stale"] and refreshed["content"] == "square() returns x ** 2."


def test_note_validation_and_delete(ctx):
    with pytest.raises(CodeContextError):
        ctx.add_note("", "body")
    warned = ctx.add_note("Ghost", "about a missing symbol", symbol="no_such_symbol")
    assert warned["warnings"]
    ctx.delete_note(warned["id"])
    with pytest.raises(NotFoundError):
        ctx.delete_note(warned["id"])
    with pytest.raises(CodeContextError, match="outside"):
        ctx.add_note("Bad path", "x", path="../elsewhere.py")


def test_notes_survive_reindex_from_scratch(ctx):
    ctx.add_note("Keep me", "Notes are not derived data.")
    ctx.index(full=True)
    assert ctx.list_notes()["count"] == 1
