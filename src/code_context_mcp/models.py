"""Plain data structures produced by the parser and consumed by the indexer."""

from __future__ import annotations

from dataclasses import dataclass, field

# Kinds whose members are chunked separately (methods, nested types).
CONTAINER_KINDS = frozenset(
    {
        "class",
        "interface",
        "struct",
        "enum",
        "trait",
        "impl",
        "module",
        "object",
        "protocol",
        "extension",
        "record",
    }
)

FUNCTION_KINDS = frozenset({"function", "method", "constructor"})


@dataclass
class Chunk:
    """One structural unit of a source file (function, class, section, ...)."""

    kind: str
    name: str
    qualified_name: str
    start_line: int  # 1-based, inclusive
    end_line: int  # 1-based, inclusive
    content: str  # exact source text of the line range
    signature: str = ""
    docstring: str = ""
    # Text used for embedding and keyword indexing. For containers this is a
    # skeleton with member bodies elided, so a class does not shadow its methods.
    index_text: str = ""
    parent: int | None = None  # index of the enclosing chunk in ParsedFile.chunks
    owner: str | None = None  # type this belongs to when declared outside it (Go, C++)
    calls: list[str] = field(default_factory=list)
    bases: list[str] = field(default_factory=list)


@dataclass
class ImportRef:
    """An import/include/require statement found in a file."""

    module: str
    names: tuple[str, ...] = ()
    line: int = 0


@dataclass
class ParsedFile:
    language: str
    chunks: list[Chunk]
    imports: list[ImportRef] = field(default_factory=list)
    has_syntax_errors: bool = False
    strategy: str = "tree-sitter"  # tree-sitter | markdown | lines
