"""Small text helpers shared by the chunker, the keyword index and search."""

from __future__ import annotations

import hashlib
import re

_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
_CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")

# Words that carry no signal in a natural-language code question.
STOPWORDS = frozenset(
    """
    a an and are as at be been but by can could did do does for from had has have
    how i if in into is it its me my of on or our should so than that the their
    them then there these they this those to was we were what when where which
    who why will with would you your
    """.split()
)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def short_hash(text: str, length: int = 12) -> str:
    return hashlib.sha1(text.encode("utf-8", "surrogatepass")).hexdigest()[:length]


def words(text: str) -> list[str]:
    """Identifier-like tokens in ``text``, in order, case preserved."""
    return _WORD_RE.findall(text)


def split_identifier(token: str) -> list[str]:
    """Split ``getUserName`` / ``get_user_name`` / ``HTTPServer2`` into lowercase parts."""
    parts: list[str] = []
    for piece in token.split("_"):
        if piece:
            parts.extend(p.lower() for p in _CAMEL_RE.findall(piece))
    return parts


def identifier_terms(text: str, limit: int = 4000) -> str:
    """Sub-words of compound identifiers in ``text``, space separated.

    The FTS tokenizer already splits on ``_`` but treats ``getUserName`` as a
    single token, so the sub-words are indexed in a separate column to make
    ``user name`` find it.
    """
    seen: set[str] = set()
    out: list[str] = []
    for token in _WORD_RE.findall(text):
        if token in seen:
            continue
        seen.add(token)
        parts = split_identifier(token)
        if len(parts) > 1:
            out.extend(parts)
            if len(out) >= limit:
                break
    return " ".join(out)


def query_terms(query: str) -> list[str]:
    """Search terms for a free-text query: tokens plus their sub-words, minus stopwords."""
    tokens = _WORD_RE.findall(query)
    terms: list[str] = []
    seen: set[str] = set()

    def add(term: str) -> None:
        key = term.lower()
        if key and key not in seen:
            seen.add(key)
            terms.append(term)

    meaningful = [t for t in tokens if t.lower() not in STOPWORDS]
    for token in meaningful or tokens:
        add(token)
        parts = split_identifier(token)
        if len(parts) > 1:
            for part in parts:
                if part not in STOPWORDS and len(part) > 1:
                    add(part)
    return terms


def collapse_whitespace(text: str) -> str:
    return " ".join(text.split())


def truncate(text: str, limit: int, marker: str = "…") -> str:
    if len(text) <= limit:
        return text
    return text[: max(0, limit - len(marker))].rstrip() + marker
