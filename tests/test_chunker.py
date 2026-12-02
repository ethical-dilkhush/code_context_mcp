from __future__ import annotations

from pathlib import Path

import pytest

from code_context_mcp.chunker import parse_source
from code_context_mcp.languages import spec_for_path

FIXTURES = Path(__file__).parent / "fixtures" / "polyglot"


def parse(name: str):
    spec = spec_for_path(name)
    assert spec is not None
    return parse_source((FIXTURES / name).read_text(), spec)


def names(parsed, kind: str | None = None) -> set[str]:
    return {c.qualified_name for c in parsed.chunks if kind is None or c.kind == kind}


EXPECTED = {
    "shapes.py": {"Circle", "Circle.area", "Circle.unit", "square", "load_shapes"},
    "store.js": {"createStore", "dispatch", "EventBus", "EventBus.on", "EventBus.flush", "Legacy.run"},
    "api.ts": {"Repository", "UserId", "Role", "UserService", "UserService.find", "Util.slugify", "main"},
    "View.tsx": {"Props", "UserCard", "App"},
    "server.go": {"Server", "Handler", "Server.Start", "NewServer"},
    "lib.rs": {"Cache", "Store", "Cache.get", "Cache.new", "util.hash", "Mode"},
    "Account.java": {"Account", "Account.deposit", "Account.Auditable", "Account.Kind"},
    "buffer.c": {"buffer", "point_t", "buffer_new", "buffer_free"},
    "widget.hpp": {"ui.Widget", "ui.Widget.size", "ui.Widget.draw", "ui.clamp", "ui.Color"},
    "Orders.cs": {"Shop.Services.OrderService", "Shop.Services.OrderService.Place", "Shop.Services.IOrderService"},
    "billing.rb": {"Billing", "Billing.Invoice", "Billing.Invoice.total", "Billing.helper"},
    "Mailer.php": {"Mailer", "Mailer.send", "Renderable", "deliver"},
    "Profile.swift": {"Profile", "Profile.init", "Profile.display", "Point", "Direction", "Drawable", "format"},
    "Cart.kt": {"Cart", "Cart.add", "Cart.Companion", "Sized", "Registry", "Tier", "checkout"},
    "deploy.sh": {"build", "release"},
}


@pytest.mark.parametrize("filename, expected", sorted(EXPECTED.items()))
def test_structural_chunks_per_language(filename, expected):
    parsed = parse(filename)
    assert parsed.strategy == "tree-sitter"
    assert not parsed.has_syntax_errors
    missing = expected - names(parsed)
    assert not missing, f"{filename}: missing {missing}; got {sorted(names(parsed))}"


def test_chunk_metadata_python():
    parsed = parse("shapes.py")
    by_name = {c.qualified_name: c for c in parsed.chunks}
    circle = by_name["Circle"]
    area = by_name["Circle.area"]
    assert circle.kind == "class" and circle.bases == ["Shape"]
    assert circle.docstring == "A circle with a radius."
    assert area.kind == "method" and parsed.chunks[area.parent].qualified_name == "Circle"
    assert area.signature.startswith("def area(self) -> float")
    assert "square" in area.calls
    # class skeleton elides member bodies so the class does not shadow its methods
    assert "math.pi * square" not in circle.index_text and "def area" in circle.index_text
    # decorators and leading comments belong to the chunk
    assert by_name["Circle.unit"].content.lstrip().startswith("@staticmethod")
    assert by_name["square"].docstring == "Squares a number."
    assert {i.module for i in parsed.imports} == {"math", "dataclasses", ".base"}


def test_line_ranges_match_content():
    for path in FIXTURES.iterdir():
        spec = spec_for_path(path.name)
        if spec is None:
            continue
        text = path.read_text()
        lines = text.split("\n")
        for chunk in parse_source(text, spec).chunks:
            assert 1 <= chunk.start_line <= chunk.end_line <= len(lines)
            assert chunk.content == "\n".join(lines[chunk.start_line - 1 : chunk.end_line])


def test_heritage_and_imports_other_languages():
    java = {c.qualified_name: c for c in parse("Account.java").chunks}
    assert java["Account"].bases == ["BaseEntity", "Auditable", "Comparable"]
    go = parse("server.go")
    assert {i.module for i in go.imports} == {"fmt", "example.com/app/store"}
    start = next(c for c in go.chunks if c.qualified_name == "Server.Start")
    assert start.kind == "method" and start.owner == "Server"


def test_markdown_sections_and_plain_text():
    md = parse("GUIDE.md")
    assert md.strategy == "markdown"
    assert "Guide > Install" in names(md)
    sql = parse("schema.sql")
    assert sql.strategy == "lines" and sql.chunks[0].kind == "block"


def test_syntax_errors_do_not_raise():
    spec = spec_for_path("broken.py")
    parsed = parse_source("def ok():\n    return 1\n\ndef broken(:\n    pass\n", spec)
    assert parsed.has_syntax_errors
    assert "ok" in names(parsed)


def test_empty_and_whitespace_sources():
    spec = spec_for_path("empty.py")
    assert parse_source("", spec).chunks == []
    assert parse_source("\n\n   \n", spec).chunks == []
