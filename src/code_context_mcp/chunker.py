"""Structure-aware chunking of source files.

``parse_source`` turns one file into ``Chunk`` objects aligned with language
constructs:

* tree-sitter languages: one chunk per function, method, class, interface,
  struct, enum, ... plus "module" chunks for top-level code between them;
* Markdown: one chunk per heading section;
* anything else: line windows split on blank lines.

Alongside the chunks it extracts the metadata the rest of the system relies
on: signatures, doc comments, enclosing type, base types, called names and
imports.
"""

from __future__ import annotations

import inspect
import re
from dataclasses import dataclass, field
from typing import Iterator

from tree_sitter import Node

from .languages import LanguageSpec, new_parser
from .models import CONTAINER_KINDS, Chunk, ImportRef, ParsedFile
from .textutil import collapse_whitespace, truncate

MAX_SIGNATURE_CHARS = 300
MAX_DOCSTRING_CHARS = 800
MAX_CALLS_PER_CHUNK = 80
WINDOW_TARGET_LINES = 60
WINDOW_MAX_LINES = 100

_IDENT_RE = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]*[?!]?")
_IDENT_TYPES = frozenset({"constant", "name", "word"})
# Fields that hold "the name" of a qualified expression, most specific first.
_NAME_FIELDS = ("name", "property", "attribute", "field", "method", "function", "value")
_CALLEE_FIELDS = ("function", "name", "method", "constructor", "type")
_JS_FUNCTION_VALUES = frozenset(
    {"arrow_function", "function_expression", "function", "generator_function", "class"}
)
_JS_NON_OWNERS = frozenset({"module", "exports", "this", "window", "self", "globalThis"})
_BODY_TYPES = frozenset(
    {
        "function_body",
        "class_body",
        "enum_class_body",
        "protocol_body",
        "block",
        "declaration_list",
        "field_declaration_list",
        "compound_statement",
        "statement_block",
        "body_statement",
        "enum_body",
        "interface_body",
    }
)
_HERITAGE_LISTS = frozenset(
    {
        "class_heritage",
        "superclass",
        "super_interfaces",
        "extends_interfaces",
        "argument_list",
        "trait_bounds",
        "delegation_specifiers",
    }
)
# Lines that carry no content of their own: closing brackets (optionally with a
# trailing comment) and bare block openers such as `type (` or `namespace ui {`.
_NOISE_LINE_RE = re.compile(
    r"^[\s)\]};,]*$"  # only closers / punctuation
    r"|^\s*[)\]}][\s)\]};,]*(//|#|--).*$"  # closer followed by a comment
    r"|^(\w+[ \t]*){1,4}[{(]$"  # bare block opener
)
_NOISE_LINES = frozenset({"end", "<?php", "?>", "#pragma once"})
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_COMMENT_MARKER_RE = re.compile(r"^(///?!?|//!|/\*\*?|\*/|\*|#!?|--)\s?")
_XML_TAG_RE = re.compile(r"</?[A-Za-z][\w:.-]*[^<>]*>")


@dataclass
class _Def:
    """A syntax node recognised as a definition."""

    kind: str
    name: str
    owner: str | None = None
    body: Node | None = None


@dataclass
class _Raw:
    """A chunk under construction, addressed by 0-based rows."""

    kind: str
    name: str
    qualified_name: str
    start_row: int
    end_row: int
    def_row: int
    signature: str = ""
    docstring: str = ""
    parent: int | None = None
    owner: str | None = None
    bases: list[str] = field(default_factory=list)
    calls: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- helpers


def _node_text(node: Node) -> str:
    return (node.text or b"").decode("utf-8", "replace")


def _iter_tree(root: Node) -> Iterator[Node]:
    """Every node under ``root`` in document order, without recursion."""
    cursor = root.walk()
    descend = True
    while True:
        if descend:
            yield cursor.node
            if cursor.goto_first_child():
                continue
        if cursor.goto_next_sibling():
            descend = True
        elif cursor.goto_parent():
            descend = False
        else:
            return


def _rightmost_name(node: Node | None, depth: int = 0) -> str | None:
    """The identifier a (possibly qualified or generic) expression refers to.

    ``a.b.c`` -> ``c``, ``ns::Type<T>`` -> ``Type``, ``foo`` -> ``foo``.
    """
    if node is None or depth > 8:
        return None
    if node.named_child_count == 0:
        if node.type.endswith("identifier") or node.type in _IDENT_TYPES:
            text = _node_text(node)
            return text if _IDENT_RE.fullmatch(text) else None
        return None
    for name in _NAME_FIELDS:
        child = node.child_by_field_name(name)
        if child is not None:
            found = _rightmost_name(child, depth + 1)
            if found:
                return found
    for child in reversed(node.named_children):
        if "argument" in child.type or "parameter" in child.type:
            continue
        found = _rightmost_name(child, depth + 1)
        if found:
            return found
    return None


def _scope_name(text: str) -> str:
    """`a::b` / `App\\Mail` / `Shop.Services` as a dotted path."""
    return ".".join(p for p in re.split(r"::|\\|\.|\s+", text) if p)


def _call_name(node: Node) -> str | None:
    for name in _CALLEE_FIELDS:
        child = node.child_by_field_name(name)
        if child is not None:
            return _rightmost_name(child)
    if node.named_child_count:
        return _rightmost_name(node.named_children[0])
    return None


def _c_declarator_name(node: Node | None) -> tuple[str | None, str | None]:
    """(name, owning scope) of a C/C++ declarator such as ``*A::m(int)``."""
    owner: str | None = None
    for _ in range(12):
        if node is None:
            return None, owner
        kind = node.type
        if kind in ("identifier", "field_identifier", "type_identifier", "destructor_name", "operator_name"):
            return collapse_whitespace(_node_text(node)), owner
        if kind in ("qualified_identifier", "scoped_identifier"):
            scope = node.child_by_field_name("scope")
            if scope is not None:
                owner = _rightmost_name(scope) or collapse_whitespace(_node_text(scope))
            node = node.child_by_field_name("name")
            continue
        if kind == "template_function":
            node = node.child_by_field_name("name")
            continue
        nxt = node.child_by_field_name("declarator")
        if nxt is None:
            nxt = next(
                (c for c in node.named_children if "declarator" in c.type or "identifier" in c.type),
                None,
            )
        node = nxt
    return None, owner


def _clean_comment(lines: list[str]) -> str:
    out: list[str] = []
    for line in lines:
        text = line.strip()
        if text.startswith(("#[", "#![", "@")):  # attributes / annotations, not prose
            continue
        text = _COMMENT_MARKER_RE.sub("", text)
        if text.endswith("*/"):
            text = text[:-2].rstrip()
        out.append(_XML_TAG_RE.sub("", text).strip())
    return truncate("\n".join(out).strip(), MAX_DOCSTRING_CHARS)


def _is_meaningful(lines: list[str]) -> bool:
    for line in lines:
        text = line.strip()
        if text and not _NOISE_LINE_RE.match(text) and text not in _NOISE_LINES:
            return True
    return False


def _windows(lines: list[str], start: int, end: int) -> list[tuple[int, int]]:
    """Split rows ``start..end`` into windows, preferring blank-line boundaries."""
    out: list[tuple[int, int]] = []
    row = start
    while end - row + 1 > WINDOW_MAX_LINES:
        blank = next(
            (r for r in range(row + WINDOW_TARGET_LINES, row + WINDOW_MAX_LINES) if not lines[r].strip()),
            None,
        )
        if blank is None:  # no paragraph break in range: cut at the hard limit
            out.append((row, row + WINDOW_MAX_LINES - 1))
            row += WINDOW_MAX_LINES
        else:
            out.append((row, blank - 1))
            row = blank + 1
    if row <= end:
        out.append((row, end))
    return out


def _trim_blank(lines: list[str], start: int, end: int) -> tuple[int, int]:
    while start <= end and not lines[start].strip():
        start += 1
    while end >= start and not lines[end].strip():
        end -= 1
    return start, end


# --------------------------------------------------------------------------- tree-sitter


class _TreeChunker:
    def __init__(self, spec: LanguageSpec, text: str) -> None:
        self.spec = spec
        self.source = text.encode("utf-8", "replace")
        self.lines = text.split("\n")
        self.raw: list[_Raw] = []
        self.imports: list[ImportRef] = []
        self._calls: list[tuple[int, str]] = []

    # -- entry point

    def run(self, root: Node) -> tuple[list[Chunk], list[ImportRef]]:
        stack: list[tuple[Node, int | None, tuple[str, ...]]] = [(root, None, ())]
        while stack:
            node, parent, scope = stack.pop()
            descend = self._visit(node, parent, scope)
            if descend is not None:
                inner, inner_parent, inner_scope = descend
                for child in reversed(inner.named_children):
                    stack.append((child, inner_parent, inner_scope))
        self._link_owners()
        self._collect_references(root)
        self._add_module_chunks()
        self._assign_calls()
        return self._finish(), self.imports

    # -- structure walk

    def _visit(
        self, node: Node, parent: int | None, scope: tuple[str, ...]
    ) -> tuple[Node, int | None, tuple[str, ...]] | None:
        spec = self.spec
        target = node
        wrapped = False
        if node.type in spec.wrappers:
            inner = self._unwrap(node)
            if inner is None:
                return node, parent, scope
            target, wrapped = inner, True

        found = self._classify(target, wrapped)
        if found is None:
            if target.type in spec.scopes:
                name_node = target.child_by_field_name("name")
                name = _scope_name(_node_text(name_node)) if name_node is not None else ""
                return target, parent, (scope + (name,) if name else scope)
            return node, parent, scope

        kind = found.kind
        if kind == "function" and parent is not None:
            kind = "method"
        index = self._emit(node, target, found, kind, parent, scope)
        if kind in CONTAINER_KINDS:
            return target, index, scope + (found.name,)
        return None  # function bodies are not searched for nested definitions

    def _unwrap(self, node: Node) -> Node | None:
        spec = self.spec
        for _ in range(4):
            inner = None
            for name in ("declaration", "definition", "value"):
                inner = node.child_by_field_name(name)
                if inner is not None:
                    break
            if inner is None:
                candidates = [
                    c for c in node.named_children if c.type in spec.definitions or c.type in spec.wrappers
                ]
                if len(candidates) != 1:
                    return None
                inner = candidates[0]
            if inner.type not in spec.wrappers:
                return inner
            node = inner
        return None

    def _body_of(self, node: Node) -> Node | None:
        body = node.child_by_field_name("body")
        if body is not None:
            return body
        for name in ("value", "right"):
            value = node.child_by_field_name(name)
            if value is not None:
                body = value.child_by_field_name("body")
                if body is not None:
                    return body
        for child in node.named_children:
            if child.type in _BODY_TYPES:
                return child
            if child.type in ("variable_declarator", "assignment_expression"):
                found = self._body_of(child)
                if found is not None:
                    return found
        return None

    def _classify(self, node: Node, wrapped: bool) -> _Def | None:
        spec = self.spec
        kind = spec.definitions.get(node.type)
        if kind is None:
            if spec.family == "js" and wrapped and node.type in _JS_FUNCTION_VALUES:
                # `export default function () {}` / `export default class {}`
                return _Def("class" if node.type == "class" else "function", "default", body=self._body_of(node))
            return None

        hook = getattr(self, f"_classify_{spec.family}", None)
        found = hook(node, kind) if hook is not None else NotImplemented
        if found is NotImplemented:
            name = _rightmost_name(node.child_by_field_name("name"))
            if not name:
                return None
            found = _Def(kind, name)
        if found is None:
            return None
        if found.body is None:
            found.body = self._body_of(node)
        if spec.require_body and found.kind in ("function", "method", "constructor") and found.body is None:
            return None
        return found

    # -- language hooks: return a _Def, None (not a definition) or NotImplemented (default rule)

    def _classify_js(self, node: Node, kind: str):
        t = node.type
        if t in ("lexical_declaration", "variable_declaration"):
            declarators = [c for c in node.named_children if c.type == "variable_declarator"]
            if len(declarators) != 1:
                return None
            name_node = declarators[0].child_by_field_name("name")
            value = declarators[0].child_by_field_name("value")
            if name_node is None or value is None or name_node.type != "identifier":
                return None
            if value.type not in _JS_FUNCTION_VALUES:
                return None
            return _Def("class" if value.type == "class" else "function", _node_text(name_node))
        if t == "expression_statement":
            expr = node.named_children[0] if node.named_child_count else None
            if expr is None or expr.type != "assignment_expression":
                return None
            left = expr.child_by_field_name("left")
            right = expr.child_by_field_name("right")
            if left is None or right is None or right.type not in _JS_FUNCTION_VALUES:
                return None
            parts = [p for p in _node_text(left).replace(" ", "").split(".") if p != "prototype"]
            if not parts or not all(_IDENT_RE.fullmatch(p) for p in parts):
                return None
            owner = parts[-2] if len(parts) > 1 and parts[-2] not in _JS_NON_OWNERS else None
            return _Def("class" if right.type == "class" else "function", parts[-1], owner)
        if t == "pair":
            key = node.child_by_field_name("key")
            value = node.child_by_field_name("value")
            if key is None or value is None or value.type not in _JS_FUNCTION_VALUES:
                return None
            if node.end_point.row - node.start_point.row < 2:
                return None  # one-line callbacks in object literals are noise
            return _Def("function", _node_text(key).strip("'\"`"))
        if t in ("field_definition", "public_field_definition"):
            name_node = node.child_by_field_name("property") or node.child_by_field_name("name")
            value = node.child_by_field_name("value")
            if name_node is None or value is None or value.type not in _JS_FUNCTION_VALUES:
                return None
            return _Def("method", _node_text(name_node))
        if t == "method_definition":
            name_node = node.child_by_field_name("name")
            return _Def("method", collapse_whitespace(_node_text(name_node))) if name_node is not None else None
        return NotImplemented

    def _classify_go(self, node: Node, kind: str):
        t = node.type
        if t == "method_declaration":
            name = _rightmost_name(node.child_by_field_name("name"))
            if not name:
                return None
            owner = None
            receiver = node.child_by_field_name("receiver")
            if receiver is not None:
                for sub in _iter_tree(receiver):
                    if sub.type == "type_identifier":
                        owner = _node_text(sub)
                        break
            return _Def("method", name, owner)
        if t in ("type_spec", "type_alias"):
            name = _rightmost_name(node.child_by_field_name("name"))
            if not name:
                return None
            type_node = node.child_by_field_name("type")
            type_kind = type_node.type if type_node is not None else ""
            mapped = {"struct_type": "struct", "interface_type": "interface"}.get(type_kind, "type")
            return _Def(mapped, name)
        return NotImplemented

    def _classify_rust(self, node: Node, kind: str):
        if node.type == "impl_item":
            name = _rightmost_name(node.child_by_field_name("type"))
            return _Def("impl", name, owner=name) if name else None
        return NotImplemented

    def _classify_c(self, node: Node, kind: str):
        t = node.type
        if t == "function_definition":
            name, owner = _c_declarator_name(node.child_by_field_name("declarator"))
            return _Def("function", name, owner) if name else None
        if t in ("struct_specifier", "union_specifier", "enum_specifier", "class_specifier"):
            if node.child_by_field_name("body") is None:
                return None  # a use of the type, not its definition
            name = _rightmost_name(node.child_by_field_name("name"))
            return _Def(kind, name) if name else None
        if t == "type_definition":
            declarators = node.children_by_field_name("declarator")
            name, _ = _c_declarator_name(declarators[-1] if declarators else None)
            if not name:
                return None
            inner = node.child_by_field_name("type")
            inner_kind = "type"
            if inner is not None and inner.child_by_field_name("body") is not None:
                inner_kind = {"enum_specifier": "enum"}.get(inner.type, "struct")
            return _Def(inner_kind, name)
        return NotImplemented

    def _classify_swift(self, node: Node, kind: str):
        t = node.type
        if t == "class_declaration":
            keyword = next(
                (c.type for c in node.children if c.type in ("class", "struct", "enum", "extension", "actor")),
                "class",
            )
            name = _rightmost_name(node.child_by_field_name("name"))
            if not name:
                return None
            mapped = {"actor": "class"}.get(keyword, keyword)
            return _Def(mapped, name, owner=name if mapped == "extension" else None)
        if t == "init_declaration":
            return _Def("constructor", "init")
        return NotImplemented

    def _classify_kotlin(self, node: Node, kind: str):
        t = node.type
        if t == "class_declaration":
            name_node = node.child_by_field_name("name") or next(
                (c for c in node.named_children if c.type in ("identifier", "type_identifier", "simple_identifier")),
                None,
            )
            name = _rightmost_name(name_node)
            if not name or name_node is None:
                return None
            header = self.source[node.start_byte : name_node.start_byte].decode("utf-8", "replace").split()
            mapped = "interface" if "interface" in header else "enum" if "enum" in header else "class"
            return _Def(mapped, name)
        if t == "companion_object":
            name = _rightmost_name(node.child_by_field_name("name")) or "Companion"
            return _Def("object", name)
        if t in ("object_declaration", "function_declaration"):
            name_node = node.child_by_field_name("name") or next(
                (c for c in node.named_children if c.type in ("identifier", "type_identifier", "simple_identifier")),
                None,
            )
            name = _rightmost_name(name_node)
            return _Def(kind, name) if name else None
        return NotImplemented

    # -- chunk construction

    def _emit(
        self, outer: Node, target: Node, found: _Def, kind: str, parent: int | None, scope: tuple[str, ...]
    ) -> int:
        start_row = outer.start_point.row
        end_row = outer.end_point.row
        if outer.end_point.column == 0 and end_row > start_row:
            end_row -= 1
        lead_row = self._leading_comment_row(start_row)

        docstring = self._python_docstring(found.body) if self.spec.family == "python" else ""
        if not docstring and lead_row < start_row:
            docstring = _clean_comment(self.lines[lead_row:start_row])

        names = list(scope)
        if found.owner and kind not in ("impl", "extension") and (not names or names[-1] != found.owner):
            names.append(found.owner)
        names.append(found.name)

        self.raw.append(
            _Raw(
                kind=kind,
                name=found.name,
                qualified_name=".".join(names),
                start_row=lead_row,
                end_row=end_row,
                def_row=target.start_point.row,
                signature=self._signature(target if outer.type == "decorated_definition" else outer, found.body),
                docstring=docstring,
                parent=parent,
                owner=found.owner,
                bases=self._bases(target) if kind in CONTAINER_KINDS else [],
            )
        )
        return len(self.raw) - 1

    def _leading_comment_row(self, row: int) -> int:
        """First row of the comment block (and Rust attributes) directly above ``row``."""
        spec = self.spec
        lines = self.lines
        start = row
        index = row - 1
        while index >= 0:
            text = lines[index].strip()
            if not text:
                break
            if spec.block_comments and text.endswith("*/"):
                opener = index
                while opener >= 0 and "/*" not in lines[opener]:
                    opener -= 1
                if opener < 0 or not lines[opener].strip().startswith("/*"):
                    break
                start = opener
                index = opener - 1
                continue
            if text.startswith(spec.line_comments):
                start = index
                index -= 1
                continue
            break
        return start

    def _signature(self, target: Node, body: Node | None) -> str:
        if body is not None and body.start_byte > target.start_byte:
            raw = self.source[target.start_byte : body.start_byte].decode("utf-8", "replace")
        else:
            raw = _node_text(target).split("\n", 1)[0]
        # Ruby and friends allow a comment between the header and the body.
        kept: list[str] = []
        for position, line in enumerate(raw.split("\n")):
            if position and line.strip().startswith(self.spec.line_comments):
                break
            kept.append(line)
        signature = collapse_whitespace(" ".join(kept)).rstrip("{:").rstrip()
        return truncate(signature, MAX_SIGNATURE_CHARS)

    def _python_docstring(self, body: Node | None) -> str:
        if body is None or body.named_child_count == 0:
            return ""
        first = body.named_children[0]
        if first.type != "expression_statement" or first.named_child_count == 0:
            return ""
        string = first.named_children[0]
        if string.type != "string":
            return ""
        parts = [_node_text(c) for c in string.named_children if c.type == "string_content"]
        text = "".join(parts) if parts else _node_text(string).strip("rRbBuUfF").strip("\"'")
        return truncate(inspect.cleandoc(text), MAX_DOCSTRING_CHARS)

    def _bases(self, node: Node) -> list[str]:
        out: list[str] = []
        for key in self.spec.heritage:
            roots: list[Node] = []
            by_field = node.child_by_field_name(key)
            if by_field is not None:
                roots.append(by_field)
            roots.extend(c for c in node.named_children if c.type == key and c != by_field)
            for root in roots:
                self._collect_heritage(root, out, 0)
        seen: set[str] = set()
        return [b for b in out if not (b in seen or seen.add(b))]

    def _collect_heritage(self, node: Node, out: list[str], depth: int) -> None:
        kind = node.type
        is_list = kind in _HERITAGE_LISTS or kind.endswith(("_clause", "_list", "_specifier", "_specifiers"))
        if is_list and depth < 5 and node.named_child_count:
            for child in node.named_children:
                if "argument" in child.type and child.type not in _HERITAGE_LISTS:
                    continue
                self._collect_heritage(child, out, depth + 1)
            return
        name = _rightmost_name(node)
        if name:
            out.append(name)

    def _link_owners(self) -> None:
        """Attach Go methods / out-of-line C++ members to their type when it is in this file."""
        containers: dict[str, int] = {}
        for index, raw in enumerate(self.raw):
            if raw.kind in CONTAINER_KINDS and raw.kind not in ("impl", "extension"):
                containers.setdefault(raw.name, index)
        for index, raw in enumerate(self.raw):
            if raw.parent is None and raw.owner and raw.owner in containers and containers[raw.owner] != index:
                raw.parent = containers[raw.owner]
                if raw.kind == "function":
                    raw.kind = "method"

    # -- imports and calls

    def _collect_references(self, root: Node) -> None:
        spec = self.spec
        handler = getattr(self, f"_import_{spec.family}", None)
        for node in _iter_tree(root):
            if not node.is_named:
                continue  # keyword tokens such as `import` share their type name with nodes
            kind = node.type
            if handler is not None and kind in spec.imports and handler(node):
                continue
            if kind in spec.calls:
                name = _call_name(node)
                if name and len(name) > 1:
                    self._calls.append((node.start_point.row, name))

    def _add_import(self, node: Node, module: str, names: tuple[str, ...] = ()) -> bool:
        module = module.strip()
        if not module:
            return False
        self.imports.append(ImportRef(module=module, names=names, line=node.start_point.row + 1))
        return True

    def _import_python(self, node: Node) -> bool:
        if node.type == "import_statement":
            added = False
            for child in node.children_by_field_name("name"):
                target = child.child_by_field_name("name") if child.type == "aliased_import" else child
                if target is not None:
                    added |= self._add_import(node, _node_text(target))
            return added
        module = node.child_by_field_name("module_name")
        if module is None:
            return False
        names: list[str] = []
        for child in node.children_by_field_name("name"):
            target = child.child_by_field_name("name") if child.type == "aliased_import" else child
            if target is not None:
                names.append(_node_text(target))
        return self._add_import(node, _node_text(module), tuple(names))

    def _import_js(self, node: Node) -> bool:
        if node.type == "call_expression":
            function = node.child_by_field_name("function")
            if function is None or _node_text(function) not in ("require", "import"):
                return False
            arguments = node.child_by_field_name("arguments")
            first = arguments.named_children[0] if arguments is not None and arguments.named_child_count else None
            if first is None or first.type != "string":
                return False
            return self._add_import(node, _node_text(first).strip("'\"`"))
        source = node.child_by_field_name("source")
        if source is None:
            return False
        self._add_import(node, _node_text(source).strip("'\"`"))
        # An `export ... from` still needs its children walked; an import does not.
        return node.type == "import_statement"

    def _import_go(self, node: Node) -> bool:
        path = node.child_by_field_name("path")
        return self._add_import(node, _node_text(path).strip('"`')) if path is not None else False

    def _import_rust(self, node: Node) -> bool:
        if node.type == "mod_item":
            if node.child_by_field_name("body") is not None:
                return False
            name = node.child_by_field_name("name")
            return self._add_import(node, f"mod {_node_text(name)}") if name is not None else False
        argument = node.child_by_field_name("argument")
        if argument is None:
            return False
        text = collapse_whitespace(_node_text(argument)).replace(" ", "")
        head, brace, rest = text.partition("{")
        names: tuple[str, ...] = ()
        if brace:
            names = tuple(p.split("::")[0] for p in rest.rstrip("}").split(",") if p and p != "self")
        return self._add_import(node, head.rstrip(":"), names)

    def _import_java(self, node: Node) -> bool:
        text = collapse_whitespace(_node_text(node)).rstrip(";")
        text = re.sub(r"^import\s+(static\s+)?", "", text)
        return self._add_import(node, text)

    def _import_kotlin(self, node: Node) -> bool:
        text = collapse_whitespace(_node_text(node))
        text = re.sub(r"^import\s+", "", text)
        text = re.sub(r"\s+as\s+\w+$", "", text)
        return self._add_import(node, text)

    def _import_c(self, node: Node) -> bool:
        path = node.child_by_field_name("path")
        return self._add_import(node, _node_text(path).strip('"<>')) if path is not None else False

    def _import_csharp(self, node: Node) -> bool:
        text = collapse_whitespace(_node_text(node)).rstrip(";")
        text = re.sub(r"^(global\s+)?using\s+(static\s+)?", "", text)
        text = text.split("=")[-1].strip()
        return self._add_import(node, text)

    def _import_ruby(self, node: Node) -> bool:
        method = node.child_by_field_name("method")
        if method is None or node.child_by_field_name("receiver") is not None:
            return False
        name = _node_text(method)
        if name not in ("require", "require_relative", "load"):
            return False
        arguments = node.child_by_field_name("arguments")
        first = arguments.named_children[0] if arguments is not None and arguments.named_child_count else None
        if first is None or first.type != "string":
            return False
        target = _node_text(first).strip("'\"")
        if name == "require_relative" and not target.startswith("."):
            target = "./" + target
        return self._add_import(node, target)

    def _import_php(self, node: Node) -> bool:
        if node.type == "namespace_use_declaration":
            added = False
            for clause in node.named_children:
                if clause.type == "namespace_use_clause":
                    text = re.sub(r"\s+as\s+\w+$", "", collapse_whitespace(_node_text(clause)))
                    added |= self._add_import(node, text.lstrip("\\"))
            return added
        first = node.named_children[0] if node.named_child_count else None
        if first is None or first.type not in ("string", "encapsed_string"):
            return False
        return self._add_import(node, _node_text(first).strip("'\""))

    def _import_swift(self, node: Node) -> bool:
        parts = collapse_whitespace(_node_text(node)).split()
        return self._add_import(node, parts[-1]) if len(parts) > 1 else False

    def _import_bash(self, node: Node) -> bool:
        name = node.child_by_field_name("name")
        if name is None or _node_text(name) not in ("source", "."):
            return False
        argument = node.child_by_field_name("argument")
        return self._add_import(node, _node_text(argument).strip("'\"")) if argument is not None else False

    # -- top-level code and finishing

    def _add_module_chunks(self) -> None:
        lines = self.lines
        covered = bytearray(len(lines))
        for raw in self.raw:
            for row in range(raw.start_row, min(raw.end_row, len(lines) - 1) + 1):
                covered[row] = 1
        row = 0
        total = len(lines)
        while row < total:
            if covered[row]:
                row += 1
                continue
            end = row
            while end + 1 < total and not covered[end + 1]:
                end += 1
            start, stop = _trim_blank(lines, row, end)
            if start <= stop and _is_meaningful(lines[start : stop + 1]):
                for win_start, win_end in _windows(lines, start, stop):
                    win_start, win_end = _trim_blank(lines, win_start, win_end)
                    if win_start <= win_end and _is_meaningful(lines[win_start : win_end + 1]):
                        self.raw.append(
                            _Raw(
                                kind="module",
                                name="<module>",
                                qualified_name="<module>",
                                start_row=win_start,
                                end_row=win_end,
                                def_row=win_start,
                                signature=truncate(collapse_whitespace(lines[win_start]), MAX_SIGNATURE_CHARS),
                            )
                        )
            row = end + 1

    def _assign_calls(self) -> None:
        if not self._calls or not self.raw:
            return
        order = sorted(range(len(self.raw)), key=lambda i: (self.raw[i].start_row, -self.raw[i].end_row))
        for row, name in self._calls:
            best: int | None = None
            for index in order:
                raw = self.raw[index]
                if raw.start_row > row:
                    break
                if raw.end_row >= row:
                    best = index  # later in `order` means more deeply nested
            if best is None:
                continue
            target = self.raw[best]
            if name != target.name and name not in target.calls and len(target.calls) < MAX_CALLS_PER_CHUNK:
                target.calls.append(name)

    def _skeleton(self, index: int, children: list[int]) -> str:
        """A container's source with each member reduced to its signature."""
        lines = self.lines
        raw = self.raw[index]
        out: list[str] = []
        row = raw.start_row
        for child_index in sorted(children, key=lambda i: self.raw[i].start_row):
            child = self.raw[child_index]
            if child.start_row < row or child.end_row > raw.end_row:
                continue
            out.extend(lines[row : child.start_row])
            def_line = lines[child.def_row] if child.def_row < len(lines) else ""
            indent = def_line[: len(def_line) - len(def_line.lstrip())]
            out.append(f"{indent}{child.signature} ...")
            row = child.end_row + 1
        out.extend(lines[row : raw.end_row + 1])
        return "\n".join(out)

    def _finish(self) -> list[Chunk]:
        lines = self.lines
        order = sorted(range(len(self.raw)), key=lambda i: (self.raw[i].start_row, -self.raw[i].end_row))
        remap = {old: new for new, old in enumerate(order)}
        children: dict[int, list[int]] = {}
        for index, raw in enumerate(self.raw):
            if raw.parent is not None:
                children.setdefault(raw.parent, []).append(index)

        chunks: list[Chunk] = []
        for old in order:
            raw = self.raw[old]
            content = "\n".join(lines[raw.start_row : raw.end_row + 1])
            index_text = self._skeleton(old, children[old]) if old in children else content
            chunks.append(
                Chunk(
                    kind=raw.kind,
                    name=raw.name,
                    qualified_name=raw.qualified_name,
                    start_line=raw.start_row + 1,
                    end_line=raw.end_row + 1,
                    content=content,
                    signature=raw.signature,
                    docstring=raw.docstring,
                    index_text=index_text,
                    parent=remap[raw.parent] if raw.parent is not None else None,
                    owner=raw.owner,
                    calls=raw.calls,
                    bases=raw.bases,
                )
            )
        return chunks


# --------------------------------------------------------------------------- fallbacks


def _chunk_markdown(text: str) -> list[Chunk]:
    lines = text.split("\n")
    headings: list[tuple[int, int, str]] = []
    in_fence = False
    for row, line in enumerate(lines):
        stripped = line.lstrip()
        if stripped.startswith(("```", "~~~")):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        match = _MD_HEADING_RE.match(line)
        if match:
            headings.append((row, len(match.group(1)), match.group(2).strip()))

    chunks: list[Chunk] = []

    def add(start: int, end: int, title: str, breadcrumb: str, heading: str) -> None:
        start, end = _trim_blank(lines, start, end)
        if start > end:
            return
        content = "\n".join(lines[start : end + 1])
        chunks.append(
            Chunk(
                kind="section",
                name=title,
                qualified_name=breadcrumb,
                start_line=start + 1,
                end_line=end + 1,
                content=content,
                signature=heading,
                index_text=content,
            )
        )

    first = headings[0][0] if headings else len(lines)
    if first > 0 and any(line.strip() for line in lines[:first]):
        add(0, first - 1, "(preamble)", "(preamble)", "")

    trail: list[tuple[int, str]] = []
    for position, (row, level, title) in enumerate(headings):
        end = headings[position + 1][0] - 1 if position + 1 < len(headings) else len(lines) - 1
        while trail and trail[-1][0] >= level:
            trail.pop()
        trail.append((level, title))
        if not any(line.strip() for line in lines[row + 1 : end + 1]):
            continue  # heading with no body of its own; its title lives on in the breadcrumb
        add(row, end, title, " > ".join(t for _, t in trail), lines[row].strip())
    return chunks


def _chunk_lines(text: str) -> list[Chunk]:
    lines = text.split("\n")
    start, end = _trim_blank(lines, 0, len(lines) - 1)
    chunks: list[Chunk] = []
    if start > end:
        return chunks
    for win_start, win_end in _windows(lines, start, end):
        win_start, win_end = _trim_blank(lines, win_start, win_end)
        if win_start > win_end:
            continue
        content = "\n".join(lines[win_start : win_end + 1])
        label = f"lines {win_start + 1}-{win_end + 1}"
        chunks.append(
            Chunk(
                kind="block",
                name=label,
                qualified_name=label,
                start_line=win_start + 1,
                end_line=win_end + 1,
                content=content,
                signature=truncate(collapse_whitespace(lines[win_start]), MAX_SIGNATURE_CHARS),
                index_text=content,
            )
        )
    return chunks


# --------------------------------------------------------------------------- public API


def parse_source(text: str, spec: LanguageSpec) -> ParsedFile:
    """Chunk ``text`` according to ``spec``. Never raises on malformed source:
    tree-sitter recovers from syntax errors and the result is flagged instead.
    """
    if spec.family == "markdown":
        return ParsedFile(language=spec.name, chunks=_chunk_markdown(text), strategy="markdown")

    parser = new_parser(spec)
    if parser is None:
        return ParsedFile(language=spec.name, chunks=_chunk_lines(text), strategy="lines")

    chunker = _TreeChunker(spec, text)
    tree = parser.parse(chunker.source)
    chunks, imports = chunker.run(tree.root_node)
    return ParsedFile(
        language=spec.name,
        chunks=chunks,
        imports=imports,
        has_syntax_errors=tree.root_node.has_error,
        strategy="tree-sitter",
    )
