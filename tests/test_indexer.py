from __future__ import annotations

import os

import numpy as np
import pytest

from code_context_mcp.embeddings import HashEmbedder
from code_context_mcp.errors import EmbeddingError

from .conftest import make_repo


def test_full_then_incremental(polyglot, make_ctx):
    ctx = make_ctx(polyglot)
    first = ctx.index()
    assert first["status"] == "ok"
    assert first["files_added"] == 17 and first["chunks_written"] > 100
    assert first["chunks_embedded"] == first["chunks_written"]

    second = ctx.index()
    assert second["files_unchanged"] == 17
    assert second["chunks_written"] == 0 and second["chunks_embedded"] == 0


def test_changed_file_reuses_unchanged_chunk_embeddings(polyglot, make_ctx):
    ctx = make_ctx(polyglot)
    ctx.index()
    path = polyglot / "shapes.py"
    path.write_text(path.read_text() + "\n\ndef perimeter(r):\n    return 2 * r\n")
    report = ctx.index()
    assert report["files_updated"] == 1 and report["files_unchanged"] == 16
    assert report["chunks_embedded"] == 1  # only the new function
    assert report["embeddings_reused"] >= 5
    assert ctx.find_symbol("perimeter")["match_count"] == 1


def test_touch_without_content_change_is_not_reparsed(polyglot, make_ctx):
    ctx = make_ctx(polyglot)
    ctx.index()
    path = polyglot / "store.js"
    os.utime(path, None)
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
    report = ctx.index()
    assert report["files_unchanged"] == 17 and report["files_updated"] == 0


def test_deleted_and_renamed_files(polyglot, make_ctx):
    ctx = make_ctx(polyglot)
    ctx.index()
    (polyglot / "deploy.sh").unlink()
    (polyglot / "lib.rs").rename(polyglot / "cache.rs")
    report = ctx.index()
    assert report["files_removed"] == 2 and report["files_added"] == 1
    assert report["chunks_embedded"] == 0, "a rename must reuse the stored embeddings"
    assert ctx.find_symbol("release")["match_count"] == 0
    assert ctx.find_symbol("Cache")["matches"][0]["path"] == "cache.rs"


def test_invalid_and_unsupported_files_are_handled(tmp_path, make_ctx):
    repo = make_repo(
        tmp_path / "repo",
        {
            "good.py": "def good():\n    return 1\n",
            "broken.py": "def broken(:\n    pass\n\ndef fine():\n    return 2\n",
            "latin1.py": "# caf\xe9\ndef cafe():\n    return 3\n".encode("latin-1"),
            "blob.py": b"\x00\x01\x02binary",
            "image.png": b"\x89PNG....",
            "notes.txt": "plain text",
            "empty.py": "",
            "node_modules/dep/index.js": "function dep() {}",
        },
    )
    ctx = make_ctx(repo)
    report = ctx.index()
    assert report["status"] == "ok"
    assert report["files_skipped_binary"] == 1
    assert report["skipped_during_scan"]["unsupported_type"] == 2
    assert report["skipped_during_scan"]["empty"] == 1
    assert ctx.find_symbol("fine")["match_count"] == 1
    assert ctx.find_symbol("cafe")["match_count"] == 1
    assert ctx.find_symbol("dep")["match_count"] == 0
    issues = {i["path"]: i["issue"] for i in ctx.status()["files_with_issues"]}
    assert "syntax errors" in issues["broken.py"]
    assert "UTF-8" in issues["latin1.py"]
    assert issues["blob.py"] == "binary content"


def test_gitignore_is_respected_without_git(tmp_path, make_ctx):
    repo = make_repo(
        tmp_path / "repo",
        {".gitignore": "generated/\n*.gen.py\n", "a.py": "def a(): pass\n", "generated/b.py": "def b(): pass\n", "c.gen.py": "def c(): pass\n"},
    )
    ctx = make_ctx(repo)
    assert ctx.index()["files_scanned"] == 1


class FlakyEmbedder(HashEmbedder):
    def __init__(self):
        super().__init__()
        self.fail = True

    def embed_documents(self, texts):
        if self.fail:
            raise EmbeddingError("simulated outage")
        return super().embed_documents(texts)


def test_embedding_failure_degrades_to_keyword_search(polyglot, make_ctx):
    ctx = make_ctx(polyglot)
    flaky = FlakyEmbedder()
    ctx.embedders._embedder = flaky
    report = ctx.index()
    assert report["status"] == "partial"
    assert report["chunks_pending_embedding"] == report["chunks_written"]
    assert any("simulated outage" in e["error"] for e in report["errors"])
    # keyword search still works while vectors are missing
    found = ctx.search("createStore", mode="keyword")
    assert found["results"][0]["name"] == "createStore"
    # the next run picks up the missing embeddings
    flaky.fail = False
    report = ctx.index()
    assert report["status"] == "ok" and report["chunks_embedded"] > 100
    assert report["chunks_pending_embedding"] == 0


def test_embedder_change_triggers_reembedding(polyglot, make_ctx):
    ctx = make_ctx(polyglot)
    total = ctx.index()["chunks_written"]

    class Other(HashEmbedder):
        @property
        def name(self):
            return "hash:other"

    ctx.embedders._embedder = Other(dim=64)
    report = ctx.index()
    assert report["chunks_embedded"] == total
    assert ctx.search("circle area", mode="semantic")["results"]


def test_hash_embedder_is_normalised_and_deterministic():
    emb = HashEmbedder()
    a = emb.embed_documents(["def load_config(path): ...", "class HttpClient"])
    assert a.shape == (2, emb.dim)
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0)
    assert np.allclose(emb.embed_query("load config"), HashEmbedder().embed_query("load config"))
    assert float(a[0] @ emb.embed_query("load config")) > float(a[1] @ emb.embed_query("load config"))


def test_status_reports_freshness(polyglot, make_ctx):
    ctx = make_ctx(polyglot)
    assert ctx.status()["state"] == "not_indexed"
    ctx.index()
    status = ctx.status()
    assert status["state"] == "ready" and status["freshness"]["up_to_date"]
    (polyglot / "new.py").write_text("def new(): pass\n")
    fresh = ctx.status()["freshness"]
    assert not fresh["up_to_date"] and fresh["new_files"] == 1


def test_watcher_keeps_index_in_sync(polyglot, make_ctx):
    import time

    from code_context_mcp.watcher import RepoWatcher

    ctx = make_ctx(polyglot)
    ctx.index()
    watcher = RepoWatcher(ctx, debounce_ms=200)
    watcher.start()
    try:
        time.sleep(0.5)
        (polyglot / "fresh.py").write_text("def freshly_added():\n    return 42\n")
        deadline = time.time() + 15
        while time.time() < deadline and ctx.find_symbol("freshly_added")["match_count"] == 0:
            time.sleep(0.2)
        assert ctx.find_symbol("freshly_added")["match_count"] == 1
    finally:
        watcher.stop()


def test_search_before_indexing_gives_clear_error(polyglot, make_ctx):
    from code_context_mcp.errors import CodeContextError

    ctx = make_ctx(polyglot)
    with pytest.raises(CodeContextError, match="Nothing is indexed"):
        ctx.search("anything")
