"""Embedding backends.

* ``fastembed`` - a local ONNX sentence-embedding model (default
  ``BAAI/bge-small-en-v1.5``). No API key, runs on CPU, downloaded once.
* ``openai`` - any OpenAI-compatible ``/embeddings`` endpoint.
* ``hash`` - deterministic feature hashing of identifier sub-words and
  character n-grams. Lexical rather than semantic, but always available, so
  the index keeps working offline or when a model fails to load.

``auto`` tries fastembed and falls back to ``hash`` with a recorded warning.
Every vector is L2-normalised float32, so cosine similarity is a dot product.
"""

from __future__ import annotations

import logging
import threading
import zlib
from typing import Protocol, Sequence

import numpy as np

from .config import Settings
from .errors import EmbeddingError
from .textutil import STOPWORDS, split_identifier, words

log = logging.getLogger(__name__)

# ~400 tokens: the header, signature, docstring and opening of the body carry most of the meaning.
MAX_EMBED_CHARS = 1500


class Embedder(Protocol):
    @property
    def name(self) -> str:
        """Stable identity (provider + model); vectors from different names are not comparable."""

    @property
    def dim(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def _normalise(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix[None, :]
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


class HashEmbedder:
    """Feature-hashed bag of identifier sub-words, word bigrams and trigrams."""

    def __init__(self, dim: int = 768) -> None:
        self._dim = dim

    @property
    def name(self) -> str:
        return f"hash:v1:{self._dim}"

    @property
    def dim(self) -> int:
        return self._dim

    def _features(self, text: str) -> dict[str, float]:
        feats: dict[str, float] = {}
        parts: list[str] = []
        for token in words(text[: MAX_EMBED_CHARS * 2]):
            lowered = token.lower()
            if lowered in STOPWORDS:
                continue
            sub = split_identifier(token) or [lowered]
            parts.extend(sub)
            if len(sub) > 1:
                feats["w:" + lowered] = feats.get("w:" + lowered, 0.0) + 1.0
        for i, part in enumerate(parts):
            feats["w:" + part] = feats.get("w:" + part, 0.0) + 1.0
            if len(part) >= 4:
                stem = part[:5]
                feats["s:" + stem] = feats.get("s:" + stem, 0.0) + 0.5
            if i:
                bigram = f"b:{parts[i - 1]}_{part}"
                feats[bigram] = feats.get(bigram, 0.0) + 0.5
        return feats

    def _vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self._dim, dtype=np.float32)
        for feature, count in self._features(text).items():
            h = zlib.crc32(feature.encode("utf-8"))
            sign = 1.0 if (h >> 31) & 1 else -1.0
            vec[h % self._dim] += sign * (1.0 + np.log(count))
        return vec

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        return _normalise(np.stack([self._vector(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalise(self._vector(text))[0]


class FastEmbedEmbedder:
    def __init__(self, model: str, cache_dir: str) -> None:
        try:
            from fastembed import TextEmbedding
        except Exception as exc:  # pragma: no cover - dependency missing
            raise EmbeddingError(f"fastembed is not installed: {exc}") from exc
        try:
            self._model = TextEmbedding(model_name=model, cache_dir=cache_dir)
        except Exception as exc:
            raise EmbeddingError(
                f"Could not load embedding model {model!r} (first use downloads it to {cache_dir}; "
                f"check network access or set CODE_CONTEXT_EMBEDDER=hash): {exc}"
            ) from exc
        self._model_name = model
        self._lock = threading.Lock()
        probe = self.embed_query("probe")
        self._dim = int(probe.shape[0])

    @property
    def name(self) -> str:
        return f"fastembed:{self._model_name}"

    @property
    def dim(self) -> int:
        return self._dim

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        clipped = [t[:MAX_EMBED_CHARS] for t in texts]
        try:
            with self._lock:
                vectors = list(self._model.embed(clipped, batch_size=32))
        except Exception as exc:
            raise EmbeddingError(f"Embedding a batch of {len(texts)} chunks failed: {exc}") from exc
        return _normalise(np.stack(vectors))

    def embed_query(self, text: str) -> np.ndarray:
        try:
            with self._lock:
                vector = next(iter(self._model.query_embed(text[:MAX_EMBED_CHARS])))
        except Exception as exc:
            raise EmbeddingError(f"Embedding the query failed: {exc}") from exc
        return _normalise(vector)[0]


class OpenAIEmbedder:
    def __init__(self, model: str, base_url: str, api_key: str | None) -> None:
        if not api_key:
            raise EmbeddingError(
                "The openai embedder needs an API key in CODE_CONTEXT_OPENAI_API_KEY or OPENAI_API_KEY"
            )
        import httpx

        self._model_name = model
        self._client = httpx.Client(
            base_url=base_url, headers={"Authorization": f"Bearer {api_key}"}, timeout=60.0
        )
        self._dim = int(self._request(["probe"]).shape[1])

    @property
    def name(self) -> str:
        return f"openai:{self._model_name}"

    @property
    def dim(self) -> int:
        return self._dim

    def _request(self, texts: Sequence[str]) -> np.ndarray:
        import httpx

        try:
            response = self._client.post("/embeddings", json={"model": self._model_name, "input": list(texts)})
        except httpx.HTTPError as exc:
            raise EmbeddingError(f"Embedding request failed: {exc}") from exc
        if response.status_code != 200:
            raise EmbeddingError(f"Embedding API returned HTTP {response.status_code}: {response.text[:300]}")
        data = sorted(response.json()["data"], key=lambda item: item["index"])
        return _normalise(np.array([item["embedding"] for item in data], dtype=np.float32))

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        out = [self._request([t[:MAX_EMBED_CHARS * 2] for t in texts[i : i + 128]]) for i in range(0, len(texts), 128)]
        return np.concatenate(out)

    def embed_query(self, text: str) -> np.ndarray:
        return self._request([text])[0]


class EmbedderHandle:
    """Lazily creates the configured embedder once and remembers why a fallback happened."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._lock = threading.Lock()
        self._embedder: Embedder | None = None
        self.warning: str | None = None

    @property
    def loaded(self) -> bool:
        return self._embedder is not None

    def get(self) -> Embedder:
        with self._lock:
            if self._embedder is None:
                self._embedder = self._create()
            return self._embedder

    def _create(self) -> Embedder:
        settings = self._settings
        choice = settings.embedder
        if choice == "hash":
            return HashEmbedder()
        if choice == "openai":
            return OpenAIEmbedder(settings.model_for("openai"), settings.openai_base_url, settings.openai_api_key)
        settings.model_cache_dir.mkdir(parents=True, exist_ok=True)
        try:
            return FastEmbedEmbedder(settings.model_for("fastembed"), str(settings.model_cache_dir))
        except EmbeddingError as exc:
            if choice == "fastembed":
                raise
            self.warning = f"Using the lexical hash embedder because the semantic model is unavailable: {exc}"
            log.warning(self.warning)
            return HashEmbedder()


def chunk_embedding_text(
    *, path: str, language: str, kind: str, qualified_name: str, signature: str, docstring: str, body: str
) -> str:
    """What gets embedded for a chunk: a descriptive header, then the code."""
    header = f"{kind} {qualified_name} ({language}) in {path}"
    parts = [header]
    if signature and signature not in body[:400]:
        parts.append(signature)
    if docstring:
        parts.append(docstring)
    parts.append(body)
    return "\n".join(parts)[:MAX_EMBED_CHARS]
