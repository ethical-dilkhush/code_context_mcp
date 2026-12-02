"""Exception types shared across the package.

Everything raised on purpose derives from ``CodeContextError`` so the CLI and
the MCP layer can show the message verbatim instead of a stack trace.
"""

from __future__ import annotations


class CodeContextError(Exception):
    """An anticipated failure with a message that is safe to show the user."""


class ConfigError(CodeContextError):
    """The repository or settings are missing or invalid."""


class StoreError(CodeContextError):
    """The index database could not be opened, read or written."""


class EmbeddingError(CodeContextError):
    """The embedding backend failed to load or to embed a batch."""


class NotFoundError(CodeContextError):
    """A chunk, file, symbol or note that was asked for does not exist."""
