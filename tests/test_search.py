from __future__ import annotations

import pytest

from code_context_mcp.errors import CodeContextError
from code_context_mcp.search import fts_match_expression


@pytest.fixture
def ctx(polyglot, make_ctx):
    ctx = make_ctx(polyglot)
    ctx.index()
    return ctx


def top(result, n=3):
    return [r["qualified_name"] for r in result["results"][:n]]


def test_keyword_search_finds_identifiers(ctx):
    result = ctx.search("buffer_new", mode="keyword")
    assert top(result, 1) == ["buffer_new"]
    assert result["results"][0]["path"] == "buffer.c"


def test_camel_case_subwords_are_searchable(ctx):
    # "createStore" is one token for FTS; its sub-words are indexed separately
    assert "createStore" in top(ctx.search("create store", mode="keyword"))


def test_semantic_and_hybrid_modes(ctx):
    semantic = ctx.search("circle radius area", mode="semantic")
    assert semantic["mode"] == "semantic"
    assert any(name.startswith("Circle") for name in top(semantic))
    hybrid = ctx.search("area of a circle")
    assert top(hybrid, 1) == ["Circle.area"]
    assert set(hybrid["results"][0]["matched_by"]) >= {"semantic", "keyword"}


def test_exact_symbol_name_ranks_first(ctx):
    assert top(ctx.search("deposit"), 1) == ["Account.deposit"]


def test_results_carry_location_and_metadata(ctx):
    r = ctx.search("Circle.area")["results"][0]
    for key in ("chunk_id", "path", "start_line", "end_line", "location", "language", "kind", "signature", "preview", "score"):
        assert key in r
    assert r["location"] == f"{r['path']}:{r['start_line']}-{r['end_line']}"


def test_filters(ctx):
    only_go = ctx.search("server start", language="go")
    assert only_go["results"] and all(r["language"] == "go" for r in only_go["results"])
    only_methods = ctx.search("total", kind="method")
    assert all(r["kind"] == "method" for r in only_methods["results"])
    only_path = ctx.search("store", path="*.js")
    assert all(r["path"].endswith(".js") for r in only_path["results"])


def test_invalid_queries(ctx):
    with pytest.raises(CodeContextError, match="empty"):
        ctx.search("   ")
    with pytest.raises(CodeContextError, match="Unknown search mode"):
        ctx.search("x", mode="fuzzy")


def test_full_source_retrieval(ctx, polyglot):
    hit = ctx.search("load_shapes")["results"][0]
    full = ctx.get_chunk(hit["chunk_id"], context_lines=2)
    assert full["content"].startswith("async def load_shapes")
    assert full["file_changed_since_index"] is False
    assert full["with_context"]["start_line"] == hit["start_line"] - 2
    method = ctx.get_chunk(ctx.search("Circle.area")["results"][0]["chunk_id"])
    assert method["parent"]["qualified_name"] == "Circle"


def test_read_file_is_confined_to_repo(ctx):
    assert ctx.read_file("shapes.py", start_line=1, end_line=1)["content"] == '"""Geometry helpers."""'
    with pytest.raises(CodeContextError, match="outside"):
        ctx.read_file("../../etc/passwd")
    with pytest.raises(CodeContextError, match="outside"):
        ctx.read_file("/etc/hosts")


def test_fts_expression_escapes_quotes():
    expr = fts_match_expression('say "hi" to getUserName')
    assert '"say"' in expr and '"getUserName"*' in expr and '"user"' in expr
    assert fts_match_expression("the a of") != ""
