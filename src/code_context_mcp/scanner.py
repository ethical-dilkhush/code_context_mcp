"""Repository scanning: which files are source code we can index.

Uses ``git ls-files`` when the repository is under git, so ``.gitignore`` is
honoured exactly; otherwise walks the tree applying the root ``.gitignore``.
Dependency and build directories are always excluded.
"""

from __future__ import annotations

import os
import stat
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import pathspec

from .config import Settings
from .languages import spec_for_path

# Never source code, whatever .gitignore says (also guards committed vendor trees).
ALWAYS_IGNORED_DIRS = frozenset(
    {
        ".git", ".hg", ".svn", "node_modules", "bower_components", ".venv", "venv",
        "__pycache__", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".tox", ".idea", ".vscode",
        ".next", ".nuxt", ".turbo", ".cache", ".gradle", "Pods", "DerivedData", ".build",
        "vendor", "third_party", ".terraform", ".code-context", "site-packages", ".eggs",
    }
)  # fmt: skip

# Usually build output. Only assumed when there is no git to tell us what is ignored,
# because `build/` or `target/` can be real source directories.
WALK_IGNORED_DIRS = frozenset({"dist", "build", "out", "target", "coverage", "env"})

ALWAYS_IGNORED_FILES = (
    "*.min.js",
    "*.min.css",
    "*.bundle.js",
    "*.map",
    "*_pb2.py",
    "*_pb2_grpc.py",
    "*.pb.go",
    "*.generated.*",
    "*.g.dart",
)


def _pathspec(lines: list[str]) -> pathspec.PathSpec:
    try:
        return pathspec.PathSpec.from_lines("gitignore", lines)
    except (KeyError, LookupError):  # pathspec < 1.0 only knows the older pattern name
        return pathspec.PathSpec.from_lines("gitwildmatch", lines)


@dataclass(frozen=True)
class ScannedFile:
    path: str  # relative to the repository root, POSIX separators
    abs_path: Path
    size: int
    mtime_ns: int
    language: str


@dataclass
class ScanResult:
    files: list[ScannedFile] = field(default_factory=list)
    skipped: dict[str, int] = field(default_factory=dict)
    examples: dict[str, list[str]] = field(default_factory=dict)
    method: str = "walk"

    def skip(self, reason: str, path: str) -> None:
        self.skipped[reason] = self.skipped.get(reason, 0) + 1
        examples = self.examples.setdefault(reason, [])
        if len(examples) < 5:
            examples.append(path)


def _git_files(root: Path) -> list[str] | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            capture_output=True,
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return [p for p in result.stdout.decode("utf-8", "surrogateescape").split("\0") if p]


def _walk_files(root: Path) -> list[str]:
    ignore = None
    gitignore = root / ".gitignore"
    if gitignore.is_file():
        try:
            ignore = _pathspec(gitignore.read_text("utf-8", "replace").splitlines())
        except Exception:  # a malformed .gitignore must not stop indexing
            ignore = None
    out: list[str] = []
    for current, dirs, files in os.walk(root):
        relative_dir = os.path.relpath(current, root).replace(os.sep, "/")
        prefix = "" if relative_dir == "." else relative_dir + "/"
        dirs[:] = sorted(
            d
            for d in dirs
            if d not in ALWAYS_IGNORED_DIRS
            and d not in WALK_IGNORED_DIRS
            and not (ignore and ignore.match_file(prefix + d + "/"))
        )
        for name in sorted(files):
            path = prefix + name
            if ignore and ignore.match_file(path):
                continue
            out.append(path)
    return out


class PathFilter:
    """Decides whether a repository-relative path is eligible for indexing."""

    def __init__(self, settings: Settings) -> None:
        self._exclude = _pathspec([*ALWAYS_IGNORED_FILES, *settings.exclude])

    def reason_to_skip(self, path: str) -> str | None:
        parts = path.split("/")
        if any(part in ALWAYS_IGNORED_DIRS for part in parts[:-1]):
            return "ignored_directory"
        if self._exclude.match_file(path):
            return "excluded_pattern"
        if spec_for_path(path) is None:
            return "unsupported_type"
        return None

    def accepts(self, path: str) -> bool:
        return self.reason_to_skip(path) is None


def scan_repository(settings: Settings) -> ScanResult:
    """List every indexable file with its size and mtime; nothing is read yet."""
    root = settings.repo_root
    result = ScanResult()
    listed = _git_files(root)
    if listed is None:
        listed = _walk_files(root)
    else:
        result.method = "git"

    path_filter = PathFilter(settings)
    for path in sorted(set(listed)):
        reason = path_filter.reason_to_skip(path)
        if reason is not None:
            result.skip(reason, path)
            continue
        abs_path = root / path
        try:
            info = os.lstat(abs_path)
        except OSError:
            continue  # listed by git but deleted from the working tree
        if not stat.S_ISREG(info.st_mode):
            result.skip("not_a_regular_file", path)
            continue
        if info.st_size == 0:
            result.skip("empty", path)
            continue
        if info.st_size > settings.max_file_bytes:
            result.skip("too_large", path)
            continue
        spec = spec_for_path(path)
        assert spec is not None
        result.files.append(
            ScannedFile(path=path, abs_path=abs_path, size=info.st_size, mtime_ns=info.st_mtime_ns, language=spec.name)
        )
    return result
