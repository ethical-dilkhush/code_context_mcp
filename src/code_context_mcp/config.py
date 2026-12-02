"""Settings: which repository to index, where the index lives, how to embed.

Resolution order for every option is: explicit argument, environment
variable, ``.codecontext.toml`` in the repository root, built-in default.
"""

from __future__ import annotations

import os
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

from .errors import ConfigError
from .textutil import short_hash

ENV_REPO = "CODE_CONTEXT_REPO"
ENV_HOME = "CODE_CONTEXT_HOME"
ENV_DB = "CODE_CONTEXT_DB"
ENV_EMBEDDER = "CODE_CONTEXT_EMBEDDER"
ENV_EMBEDDING_MODEL = "CODE_CONTEXT_EMBEDDING_MODEL"
ENV_MAX_FILE_KB = "CODE_CONTEXT_MAX_FILE_KB"
ENV_OPENAI_BASE_URL = "CODE_CONTEXT_OPENAI_BASE_URL"
ENV_OPENAI_API_KEY = "CODE_CONTEXT_OPENAI_API_KEY"

CONFIG_FILE = ".codecontext.toml"
EMBEDDERS = ("auto", "fastembed", "hash", "openai")
DEFAULT_MODELS = {
    "fastembed": "BAAI/bge-small-en-v1.5",
    "openai": "text-embedding-3-small",
}
DEFAULT_MAX_FILE_KB = 1024


@dataclass(frozen=True)
class Settings:
    repo_root: Path
    db_path: Path
    home: Path
    embedder: str = "auto"
    embedding_model: str | None = None  # None -> the provider's default
    max_file_bytes: int = DEFAULT_MAX_FILE_KB * 1024
    exclude: tuple[str, ...] = ()
    openai_base_url: str = "https://api.openai.com/v1"

    @property
    def model_cache_dir(self) -> Path:
        return self.home / "models"

    def model_for(self, provider: str) -> str:
        return self.embedding_model or DEFAULT_MODELS[provider]

    @property
    def openai_api_key(self) -> str | None:
        # Read on demand so the key never sits in a Settings repr or a log line.
        return os.environ.get(ENV_OPENAI_API_KEY) or os.environ.get("OPENAI_API_KEY")


def default_home() -> Path:
    return Path(os.environ.get(ENV_HOME) or "~/.code-context").expanduser()


def default_db_path(repo_root: Path, home: Path) -> Path:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", repo_root.name).strip("-") or "repo"
    return home / "indexes" / f"{slug}-{short_hash(str(repo_root), 10)}.db"


def _read_repo_config(repo_root: Path) -> dict:
    path = repo_root / CONFIG_FILE
    if not path.is_file():
        return {}
    try:
        with path.open("rb") as handle:
            return tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"Could not read {path}: {exc}") from exc


def resolve_repo_root(repo: str | os.PathLike[str] | None) -> Path:
    raw = repo or os.environ.get(ENV_REPO)
    if not raw:
        raise ConfigError(
            "No repository configured. Pass a path (for example `code-context serve /path/to/repo`), "
            f"set {ENV_REPO}, or call the index_repository tool with a path."
        )
    root = Path(raw).expanduser()
    try:
        root = root.resolve(strict=True)
    except OSError as exc:
        raise ConfigError(f"Repository path does not exist: {root}") from exc
    if not root.is_dir():
        raise ConfigError(f"Repository path is not a directory: {root}")
    return root


def load_settings(
    repo: str | os.PathLike[str] | None = None,
    *,
    db_path: str | os.PathLike[str] | None = None,
    embedder: str | None = None,
    embedding_model: str | None = None,
) -> Settings:
    repo_root = resolve_repo_root(repo)
    file_config = _read_repo_config(repo_root)
    home = default_home()

    chosen_embedder = (embedder or os.environ.get(ENV_EMBEDDER) or file_config.get("embedder") or "auto").lower()
    if chosen_embedder not in EMBEDDERS:
        raise ConfigError(f"Unknown embedder {chosen_embedder!r}; choose one of: {', '.join(EMBEDDERS)}")

    raw_kb = os.environ.get(ENV_MAX_FILE_KB) or file_config.get("max_file_kb") or DEFAULT_MAX_FILE_KB
    try:
        max_kb = int(raw_kb)
        if max_kb <= 0:
            raise ValueError
    except (TypeError, ValueError):
        raise ConfigError(f"max_file_kb must be a positive integer, got {raw_kb!r}") from None

    exclude = file_config.get("exclude") or []
    if not isinstance(exclude, list) or not all(isinstance(p, str) for p in exclude):
        raise ConfigError(f"`exclude` in {CONFIG_FILE} must be a list of glob patterns")

    raw_db = db_path or os.environ.get(ENV_DB)
    resolved_db = Path(raw_db).expanduser().resolve() if raw_db else default_db_path(repo_root, home)

    return Settings(
        repo_root=repo_root,
        db_path=resolved_db,
        home=home,
        embedder=chosen_embedder,
        embedding_model=embedding_model or os.environ.get(ENV_EMBEDDING_MODEL) or file_config.get("embedding_model"),
        max_file_bytes=max_kb * 1024,
        exclude=tuple(exclude),
        openai_base_url=(
            os.environ.get(ENV_OPENAI_BASE_URL) or file_config.get("openai_base_url") or "https://api.openai.com/v1"
        ).rstrip("/"),
    )
