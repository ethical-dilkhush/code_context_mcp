"""Relationships between indexed code: imports, calls, inheritance, members.

Edges are name based (no type inference), so each resolved edge carries a
confidence: ``high`` when caller and callee share a file or one file imports
the other, ``medium`` for the same directory, ``low`` for a repository-wide
name match.
"""

from __future__ import annotations

import json
import posixpath
import threading
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

from .languages import get_spec
from .models import CONTAINER_KINDS
from .search import chunk_view
from .store import Store

NON_DEFINITION_KINDS = frozenset({"module", "block", "section"})
JS_EXTENSIONS = (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".mts", ".cts")
MAX_TARGETS_PER_NAME = 3
MAX_CALLERS = 25


@dataclass
class _PathIndex:
    paths: set[str] = field(default_factory=set)
    by_basename: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))
    by_dir: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))

    def exact(self, candidate: str) -> list[str]:
        candidate = posixpath.normpath(candidate)
        return [candidate] if candidate in self.paths else []

    def suffix(self, candidate: str) -> list[str]:
        """Indexed paths equal to ``candidate`` or ending in ``/candidate``."""
        candidate = candidate.strip("/")
        base = posixpath.basename(candidate)
        return [p for p in self.by_basename.get(base, ()) if p == candidate or p.endswith("/" + candidate)]


def _first(*groups: list[str]) -> list[str]:
    for group in groups:
        if group:
            return group[:5]
    return []


class Relations:
    def __init__(self, store: Store) -> None:
        self.store = store
        self._lock = threading.Lock()
        self._generation = -1
        self._index = _PathIndex()
        self._imports: dict[str, list[dict[str, Any]]] = {}
        self._imported_by: dict[str, list[dict[str, Any]]] = {}

    # ------------------------------------------------------------------ import graph

    def _refresh(self) -> None:
        generation = self.store.generation()
        with self._lock:
            if generation == self._generation:
                return
            index = _PathIndex()
            for path in self.store.indexed_paths():
                index.paths.add(path)
                index.by_basename[posixpath.basename(path)].append(path)
                index.by_dir[posixpath.dirname(path)].append(path)
            imports: dict[str, list[dict[str, Any]]] = defaultdict(list)
            imported_by: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for row in self.store.all_imports():
                names = json.loads(row["names"])
                resolved = [p for p in self._resolve(index, row["path"], row["language"], row["module"], names) if p != row["path"]]
                imports[row["path"]].append({"module": row["module"], "line": row["line"], "resolved": resolved})
                for target in resolved:
                    imported_by[target].append({"path": row["path"], "line": row["line"], "module": row["module"]})
            self._index, self._imports, self._imported_by = index, dict(imports), dict(imported_by)
            self._generation = generation

    def _resolve(self, idx: _PathIndex, importer: str, language: str, module: str, names: list[str]) -> list[str]:
        spec = get_spec(language)
        family = spec.family if spec else ""
        here = posixpath.dirname(importer)
        join = lambda *parts: posixpath.normpath(posixpath.join(*parts))  # noqa: E731

        if family == "python":
            if module.startswith("."):
                dots = len(module) - len(module.lstrip("."))
                base = here
                for _ in range(dots - 1):
                    base = posixpath.dirname(base)
                rest = module.lstrip(".").replace(".", "/")
                target = join(base, rest) if rest else base
                found = idx.exact(target + ".py") or idx.exact(target + "/__init__.py")
                submodules = [p for n in names for p in idx.exact(f"{target}/{n}.py")]
                return _first(found + submodules)
            rel = module.replace(".", "/")
            submodules = [p for n in names for p in idx.suffix(f"{rel}/{n}.py")]
            return _first(idx.suffix(rel + ".py"), idx.suffix(rel + "/__init__.py"), submodules)

        if family == "js":
            if module.startswith("."):
                target = join(here, module)
            elif module.startswith(("@/", "~/")):
                target = module[2:]
            else:
                return []  # a package from node_modules
            lookup = idx.exact if module.startswith(".") else idx.suffix
            for candidate in (target, *(target + e for e in JS_EXTENSIONS), *(f"{target}/index{e}" for e in JS_EXTENSIONS)):
                found = lookup(candidate)
                if found:
                    return found[:1]
            return []

        if family == "c":
            return _first(idx.exact(join(here, module)), idx.suffix(module))

        if family == "go":
            out: list[str] = []
            for directory, files in idx.by_dir.items():
                if directory and (module == directory or module.endswith("/" + directory)):
                    out.extend(f for f in files if f.endswith(".go") and not f.endswith("_test.go"))
            return sorted(out)[:10]

        if family == "rust":
            if module.startswith("mod "):
                name = module[4:].strip()
                stem = posixpath.splitext(posixpath.basename(importer))[0]
                base = here if stem in ("lib", "main", "mod") else join(here, stem)
                return _first(idx.exact(f"{base}/{name}.rs") + idx.exact(f"{base}/{name}/mod.rs"))
            parts = [p for p in module.split("::") if p not in ("crate", "self", "super", "")]
            for size in range(len(parts), 0, -1):
                rel = "/".join(parts[:size])
                found = idx.suffix(rel + ".rs") or idx.suffix(rel + "/mod.rs")
                if found:
                    return found[:3]
            return []

        if family in ("java", "kotlin"):
            parts = module.removesuffix(".*").split(".")
            for size in range(len(parts), 1, -1):
                rel = "/".join(parts[:size])
                found = idx.suffix(rel + ".java") + idx.suffix(rel + ".kt")
                if found:
                    return found[:3]
                if size == len(parts) and module.endswith(".*"):
                    found = [p for p in idx.by_dir.get(rel, [])] or [
                        p for d, files in idx.by_dir.items() if d.endswith("/" + rel) for p in files
                    ]
                    if found:
                        return sorted(found)[:10]
            return []

        if family == "php":
            if module.endswith(".php") or "/" in module:
                return _first(idx.exact(join(here, module)), idx.suffix(module))
            parts = module.split("\\")
            return _first(idx.suffix("/".join(parts[-2:]) + ".php"), idx.suffix(parts[-1] + ".php"))

        if family == "ruby":
            name = module if module.endswith(".rb") else module + ".rb"
            if module.startswith("."):
                return idx.exact(join(here, name))
            return _first(idx.suffix(name))

        if family == "bash":
            return _first(idx.exact(join(here, module)), idx.suffix(module.lstrip("./")))

        return []

    def file_dependencies(self, path: str) -> dict[str, Any]:
        self._refresh()
        imports = self._imports.get(path, [])
        return {
            "imports": imports,
            "internal_dependencies": sorted({p for imp in imports for p in imp["resolved"]}),
            "external_modules": sorted({imp["module"] for imp in imports if not imp["resolved"]}),
            "imported_by": sorted(self._imported_by.get(path, []), key=lambda x: (x["path"], x["line"])),
        }

    def _linked(self, a: str, b: str) -> bool:
        if a == b:
            return True
        return any(b in imp["resolved"] for imp in self._imports.get(a, [])) or any(
            a in imp["resolved"] for imp in self._imports.get(b, [])
        )

    def confidence(self, source_path: str, target_path: str) -> str:
        self._refresh()
        if self._linked(source_path, target_path):
            return "high"
        if posixpath.dirname(source_path) == posixpath.dirname(target_path):
            return "medium"
        return "low"

    # ------------------------------------------------------------------ symbol graph

    def definitions(self, name: str, *, containers_only: bool = False) -> list:
        rows = [r for r in self.store.chunks_named(name, limit=200) if r["kind"] not in NON_DEFINITION_KINDS]
        exact = [r for r in rows if r["name"] == name or r["qualified_name"] == name]
        rows = exact or rows
        if containers_only:
            rows = [r for r in rows if r["kind"] in CONTAINER_KINDS or r["kind"] == "type"]
        return rows

    @staticmethod
    def _same_family(row, others: list) -> list:
        """Only code that can actually call each other: same language family (js/ts/tsx, c/cpp, ...)."""
        spec = get_spec(row["language"])
        family = spec.family if spec else row["language"]

        def family_of(other) -> str:
            other_spec = get_spec(other["language"])
            return other_spec.family if other_spec else other["language"]

        return [o for o in others if family_of(o) == family]

    def _ranked_targets(self, source_path: str, rows: list) -> list[tuple[Any, str]]:
        order = {"high": 0, "medium": 1, "low": 2}
        scored = [(row, self.confidence(source_path, row["path"])) for row in rows]
        return sorted(scored, key=lambda item: (order[item[1]], item[0]["path"], item[0]["start_line"]))

    def callees(self, row) -> tuple[list[dict[str, Any]], list[str]]:
        resolved: list[dict[str, Any]] = []
        external: list[str] = []
        for name in json.loads(row["calls"]):
            targets = self._same_family(row, [t for t in self.definitions(name) if t["uid"] != row["uid"]])
            if not targets:
                external.append(name)
                continue
            ranked = self._ranked_targets(row["path"], targets)
            resolved.append(
                {
                    "name": name,
                    "candidates": len(ranked),
                    "targets": [_edge(t, conf) for t, conf in ranked[:MAX_TARGETS_PER_NAME]],
                }
            )
        return resolved, external

    def callers(self, row) -> tuple[list[dict[str, Any]], int]:
        refs = self._same_family(row, [r for r in self.store.referencing_chunks(row["name"], "call") if r["uid"] != row["uid"]])
        ranked = self._ranked_targets(row["path"], refs)
        return [_edge(r, conf) for r, conf in ranked[:MAX_CALLERS]], len(ranked)

    def related(self, row, depth: int = 1) -> dict[str, Any]:
        self._refresh()
        out: dict[str, Any] = {"chunk": chunk_view(row, preview_lines=0)}

        if row["parent_uid"]:
            parents = self.store.chunks_by_uids([row["parent_uid"]])
            if parents:
                out["parent"] = _edge(parents[0], "high")
        members = self.store.children_of(row["uid"])
        if members:
            out["members"] = [_edge(m, "high") for m in members]

        calls, external = self.callees(row)
        out["calls"] = calls
        if external:
            out["external_calls"] = external
        callers, total_callers = self.callers(row)
        out["called_by"] = callers
        if total_callers > len(callers):
            out["called_by_total"] = total_callers
        namesakes = len(self._same_family(row, self.definitions(row["name"])))
        if callers and namesakes > 1:
            out["called_by_note"] = (
                f"{namesakes} definitions are named {row['name']!r}; callers are matched by name, "
                "so prefer high-confidence edges."
            )

        bases = json.loads(row["bases"])
        if bases:
            out["bases"] = []
            for name in bases:
                targets = self._ranked_targets(
                    row["path"], self._same_family(row, self.definitions(name, containers_only=True))
                )
                out["bases"].append(
                    {"name": name, "targets": [_edge(t, conf) for t, conf in targets[:MAX_TARGETS_PER_NAME]]}
                )
        if row["kind"] in CONTAINER_KINDS or row["kind"] == "type":
            subclasses = self._same_family(
                row, [r for r in self.store.referencing_chunks(row["name"], "base") if r["uid"] != row["uid"]]
            )
            if subclasses:
                out["subclasses"] = [_edge(r, conf) for r, conf in self._ranked_targets(row["path"], subclasses)[:MAX_CALLERS]]

        deps = self.file_dependencies(row["path"])
        out["file_dependencies"] = {
            "internal": deps["internal_dependencies"],
            "external": deps["external_modules"],
            "imported_by": sorted({d["path"] for d in deps["imported_by"]}),
        }
        if depth > 1:
            out["call_graph"] = self.call_graph(row, depth=depth)
        return out

    def call_graph(self, root, *, depth: int = 2, direction: str = "out", max_nodes: int = 40) -> dict[str, Any]:
        """Breadth-first walk of calls (``out``) or callers (``in``), best-confidence edges only."""
        depth = max(1, min(depth, 4))
        nodes: dict[str, dict[str, Any]] = {root["uid"]: _edge(root, "high")}
        edges: list[dict[str, str]] = []
        queue = deque([(root, 0)])
        while queue and len(nodes) < max_nodes:
            current, level = queue.popleft()
            if level >= depth:
                continue
            if direction == "out":
                neighbours = []
                for call in self.callees(current)[0]:
                    best = call["targets"][0]
                    if best["confidence"] != "low" or call["candidates"] == 1:
                        neighbours.append(best["chunk_id"])
            else:
                neighbours = [c["chunk_id"] for c in self.callers(current)[0] if c["confidence"] != "low"]
            for uid in neighbours:
                edges.append({"from": current["uid"], "to": uid} if direction == "out" else {"from": uid, "to": current["uid"]})
                if uid in nodes:
                    continue
                rows = self.store.chunks_by_uids([uid])
                if not rows:
                    continue
                nodes[uid] = _edge(rows[0], self.confidence(root["path"], rows[0]["path"]))
                queue.append((rows[0], level + 1))
                if len(nodes) >= max_nodes:
                    break
        return {"direction": direction, "depth": depth, "nodes": list(nodes.values()), "edges": edges}


def _edge(row, confidence: str) -> dict[str, Any]:
    out = {
        "chunk_id": row["uid"],
        "qualified_name": row["qualified_name"],
        "kind": row["kind"],
        "location": f"{row['path']}:{row['start_line']}-{row['end_line']}",
        "confidence": confidence,
    }
    if row["signature"]:
        out["signature"] = row["signature"]
    return out
