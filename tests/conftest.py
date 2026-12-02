from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from code_context_mcp.config import load_settings
from code_context_mcp.service import CodeContext

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    """Keep indexes and model caches out of the real ~/.code-context."""
    monkeypatch.setenv("CODE_CONTEXT_HOME", str(tmp_path / "home"))
    for var in ("CODE_CONTEXT_REPO", "CODE_CONTEXT_DB", "CODE_CONTEXT_EMBEDDER", "CODE_CONTEXT_EMBEDDING_MODEL"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def polyglot(tmp_path) -> Path:
    target = tmp_path / "polyglot"
    shutil.copytree(FIXTURES / "polyglot", target)
    return target


def make_repo(root: Path, files: dict[str, str | bytes]) -> Path:
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content)
    return root


@pytest.fixture
def make_ctx():
    created: list[CodeContext] = []

    def factory(repo: Path, embedder: str = "hash") -> CodeContext:
        ctx = CodeContext(load_settings(repo, embedder=embedder))
        created.append(ctx)
        return ctx

    yield factory
    for ctx in created:
        ctx.close()
