"""Keeps the index in sync with the working tree while the server runs."""

from __future__ import annotations

import logging
import os
import threading
from typing import TYPE_CHECKING

from watchfiles import Change, watch

from .scanner import PathFilter

if TYPE_CHECKING:
    from .service import CodeContext

log = logging.getLogger(__name__)


class RepoWatcher:
    """Runs an incremental index shortly after supported files change on disk."""

    def __init__(self, ctx: "CodeContext", debounce_ms: int = 1500) -> None:
        self.ctx = ctx
        self.debounce_ms = debounce_ms
        self._filter = PathFilter(ctx.settings)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _relevant(self, change: Change, path: str) -> bool:
        try:
            relative = os.path.relpath(path, self.ctx.settings.repo_root).replace(os.sep, "/")
        except ValueError:
            return False
        if relative.startswith(".."):
            return False
        return self._filter.accepts(relative)

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="code-context-watch", daemon=True)
        self._thread.start()
        self.ctx.watching = True

    def stop(self) -> None:
        self._stop.set()
        self.ctx.watching = False
        if self._thread:
            self._thread.join(timeout=5)

    def _loop(self) -> None:
        root = str(self.ctx.settings.repo_root)
        try:
            for changes in watch(
                root,
                watch_filter=self._relevant,
                stop_event=self._stop,
                debounce=self.debounce_ms,
                raise_interrupt=False,
            ):
                if self._stop.is_set():
                    break
                log.info("%d file change(s) detected; updating the index", len(changes))
                try:
                    report = self.ctx.indexer.index(trigger="watch")
                    log.info("watch re-index: %s", report.status)
                except Exception:
                    log.exception("re-index after file change failed")
        except Exception:
            log.exception("file watcher stopped")
        finally:
            self.ctx.watching = False
