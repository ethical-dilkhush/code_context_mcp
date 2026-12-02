from __future__ import annotations

import pytest

from .conftest import make_repo


@pytest.fixture
def ctx(tmp_path, make_ctx):
    repo = make_repo(
        tmp_path / "repo",
        {
            "app/models.py": "class Base:\n    pass\n\n\nclass User(Base):\n    def name(self):\n        return format_name(self)\n\n\ndef format_name(u):\n    return str(u)\n",
            "app/service.py": "from .models import User\n\n\ndef load_user(uid):\n    user = User()\n    return user.name()\n",
            "app/__init__.py": "",
            "cli.py": "from app.service import load_user\n\n\ndef main():\n    print(load_user(1))\n",
            "web/api.ts": "import { fetchUser } from './client';\n\nexport function show(id: string) {\n  return fetchUser(id);\n}\n",
            "web/client.ts": "export function fetchUser(id: string) {\n  return fetch('/u/' + id);\n}\n",
            "native/buf.c": '#include "buf.h"\n\nint buf_len(struct buf *b) { return b->len; }\n',
            "native/buf.h": "struct buf { int len; };\nint buf_len(struct buf *b);\n",
            "crate/src/lib.rs": "mod cache;\npub fn run() { cache::get(); }\n",
            "crate/src/cache.rs": "pub fn get() {}\n",
            "ruby/name.rb": "def name\n  'other language'\nend\n",
        },
    )
    ctx = make_ctx(repo)
    ctx.index()
    return ctx


def test_python_import_resolution(ctx):
    deps = ctx.relations.file_dependencies("app/service.py")
    assert deps["internal_dependencies"] == ["app/models.py"]
    assert {d["path"] for d in deps["imported_by"]} == {"cli.py"}
    assert ctx.relations.file_dependencies("cli.py")["internal_dependencies"] == ["app/service.py"]


def test_other_languages_import_resolution(ctx):
    assert ctx.relations.file_dependencies("web/api.ts")["internal_dependencies"] == ["web/client.ts"]
    assert ctx.relations.file_dependencies("native/buf.c")["internal_dependencies"] == ["native/buf.h"]
    assert ctx.relations.file_dependencies("crate/src/lib.rs")["internal_dependencies"] == ["crate/src/cache.rs"]


def test_calls_and_callers(ctx):
    related = ctx.related(symbol="load_user")
    calls = {c["name"]: c["targets"][0] for c in related["calls"]}
    assert calls["User"]["location"].startswith("app/models.py")
    assert calls["User"]["confidence"] == "high"  # service.py imports models.py
    callers = [c["qualified_name"] for c in related["called_by"]]
    assert callers == ["main"]


def test_calls_do_not_cross_language_families(ctx):
    related = ctx.related(symbol="load_user")
    for call in related["calls"]:
        for target in call["targets"]:
            assert not target["location"].startswith("ruby/")


def test_inheritance_and_members(ctx):
    user = ctx.related(symbol="User")
    assert user["bases"][0]["targets"][0]["qualified_name"] == "Base"
    assert [m["qualified_name"] for m in user["members"]] == ["User.name"]
    base = ctx.related(symbol="Base")
    assert [s["qualified_name"] for s in base["subclasses"]] == ["User"]
    method = ctx.related(symbol="User.name")
    assert method["parent"]["qualified_name"] == "User"


def test_call_graph(ctx):
    graph = ctx.call_graph(symbol="main", direction="out", depth=3)
    names = {n["qualified_name"] for n in graph["nodes"]}
    assert {"main", "load_user", "User"} <= names
    callers = ctx.call_graph(symbol="format_name", direction="in", depth=3)
    assert {"User.name"} <= {n["qualified_name"] for n in callers["nodes"]}


def test_outline(ctx):
    outline = ctx.outline("app/models.py")
    assert [s["name"] for s in outline["symbols"]] == ["Base", "User", "User.name", "format_name"]
    assert outline["symbols"][2]["depth"] == 1
    assert {i["path"] for i in outline["imported_by"]} == {"app/service.py"}


def test_find_symbol_qualified(ctx):
    assert ctx.find_symbol("User.name")["matches"][0]["qualified_name"] == "User.name"
    assert ctx.find_symbol("does_not_exist")["hint"]
