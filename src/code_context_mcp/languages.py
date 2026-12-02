"""Language registry: file extensions, tree-sitter grammars and node-type maps.

Each ``LanguageSpec`` tells the chunker which syntax nodes are definitions
(and what kind), which nodes are calls, imports and inheritance clauses, and
how comments look. Languages without a grammar fall back to Markdown-section
or line-window chunking.
"""

from __future__ import annotations

import importlib
import threading
from dataclasses import dataclass, field
from typing import Mapping

from tree_sitter import Language, Parser


@dataclass(frozen=True)
class LanguageSpec:
    name: str
    extensions: tuple[str, ...]
    # (module, factory function) of the tree-sitter grammar; None means no structural parsing.
    grammar: tuple[str, str] | None = None
    # Shared behaviour key for hooks and import resolution (e.g. js/ts/tsx -> "js").
    family: str = ""
    # node type -> chunk kind. Some entries are conditional and refined by chunker hooks.
    definitions: Mapping[str, str] = field(default_factory=dict)
    # Namespace-like nodes: they qualify names but do not become chunks.
    scopes: frozenset[str] = frozenset()
    # Nodes that wrap a definition (decorators, `export`, templates); the chunk spans the wrapper.
    wrappers: frozenset[str] = frozenset()
    calls: frozenset[str] = frozenset()
    # Field names or child node types that hold base classes / implemented interfaces.
    heritage: tuple[str, ...] = ()
    imports: frozenset[str] = frozenset()
    line_comments: tuple[str, ...] = ("//",)
    block_comments: bool = True
    # Skip function-like nodes that have no body (interface/abstract declarations).
    require_body: bool = False


_JS_DEFINITIONS = {
    "function_declaration": "function",
    "generator_function_declaration": "function",
    "class_declaration": "class",
    "method_definition": "method",
    # Conditional: only when the value is a function or class (see chunker hooks).
    "lexical_declaration": "function",
    "variable_declaration": "function",
    "expression_statement": "function",
    "pair": "function",
    "field_definition": "method",
}

_TS_DEFINITIONS = {
    **_JS_DEFINITIONS,
    "abstract_class_declaration": "class",
    "interface_declaration": "interface",
    "type_alias_declaration": "type",
    "enum_declaration": "enum",
    "public_field_definition": "method",
}

_JS_COMMON = dict(
    family="js",
    scopes=frozenset({"internal_module", "module"}),
    wrappers=frozenset({"export_statement"}),
    calls=frozenset({"call_expression", "new_expression"}),
    heritage=("class_heritage", "extends_type_clause"),
    imports=frozenset({"import_statement", "export_statement", "call_expression"}),
)

_C_DEFINITIONS = {
    "function_definition": "function",
    "struct_specifier": "struct",
    "union_specifier": "struct",
    "enum_specifier": "enum",
    "type_definition": "type",
}

SPECS: tuple[LanguageSpec, ...] = (
    LanguageSpec(
        name="python",
        extensions=(".py", ".pyi"),
        grammar=("tree_sitter_python", "language"),
        family="python",
        definitions={"function_definition": "function", "class_definition": "class"},
        wrappers=frozenset({"decorated_definition"}),
        calls=frozenset({"call"}),
        heritage=("superclasses",),
        imports=frozenset({"import_statement", "import_from_statement"}),
        line_comments=("#",),
        block_comments=False,
    ),
    LanguageSpec(
        name="javascript",
        extensions=(".js", ".jsx", ".mjs", ".cjs"),
        grammar=("tree_sitter_javascript", "language"),
        definitions=_JS_DEFINITIONS,
        **_JS_COMMON,
    ),
    LanguageSpec(
        name="typescript",
        extensions=(".ts", ".mts", ".cts"),
        grammar=("tree_sitter_typescript", "language_typescript"),
        definitions=_TS_DEFINITIONS,
        **_JS_COMMON,
    ),
    LanguageSpec(
        name="tsx",
        extensions=(".tsx",),
        grammar=("tree_sitter_typescript", "language_tsx"),
        definitions=_TS_DEFINITIONS,
        **_JS_COMMON,
    ),
    LanguageSpec(
        name="go",
        extensions=(".go",),
        grammar=("tree_sitter_go", "language"),
        family="go",
        definitions={
            "function_declaration": "function",
            "method_declaration": "method",
            "type_spec": "type",
            "type_alias": "type",
        },
        wrappers=frozenset({"type_declaration"}),
        calls=frozenset({"call_expression"}),
        imports=frozenset({"import_spec"}),
    ),
    LanguageSpec(
        name="rust",
        extensions=(".rs",),
        grammar=("tree_sitter_rust", "language"),
        family="rust",
        definitions={
            "function_item": "function",
            "struct_item": "struct",
            "union_item": "struct",
            "enum_item": "enum",
            "trait_item": "trait",
            "impl_item": "impl",
            "type_item": "type",
            "macro_definition": "macro",
        },
        scopes=frozenset({"mod_item"}),
        calls=frozenset({"call_expression"}),
        heritage=("trait", "bounds"),
        imports=frozenset({"use_declaration", "mod_item"}),
        line_comments=("//", "#["),
    ),
    LanguageSpec(
        name="java",
        extensions=(".java",),
        grammar=("tree_sitter_java", "language"),
        family="java",
        definitions={
            "class_declaration": "class",
            "interface_declaration": "interface",
            "annotation_type_declaration": "interface",
            "enum_declaration": "enum",
            "record_declaration": "record",
            "method_declaration": "method",
            "constructor_declaration": "constructor",
        },
        calls=frozenset({"method_invocation", "object_creation_expression"}),
        heritage=("superclass", "interfaces", "extends_interfaces"),
        imports=frozenset({"import_declaration"}),
        require_body=True,
    ),
    LanguageSpec(
        name="c",
        extensions=(".c",),
        grammar=("tree_sitter_c", "language"),
        family="c",
        definitions=_C_DEFINITIONS,
        calls=frozenset({"call_expression"}),
        imports=frozenset({"preproc_include"}),
    ),
    LanguageSpec(
        name="cpp",
        # Headers are parsed as C++, which also accepts nearly all C.
        extensions=(".cpp", ".cc", ".cxx", ".hpp", ".hh", ".hxx", ".h"),
        grammar=("tree_sitter_cpp", "language"),
        family="c",
        definitions={
            **_C_DEFINITIONS,
            "class_specifier": "class",
            "alias_declaration": "type",
            "concept_definition": "type",
        },
        scopes=frozenset({"namespace_definition"}),
        wrappers=frozenset({"template_declaration"}),
        calls=frozenset({"call_expression", "new_expression"}),
        heritage=("base_class_clause",),
        imports=frozenset({"preproc_include"}),
    ),
    LanguageSpec(
        name="c_sharp",
        extensions=(".cs",),
        grammar=("tree_sitter_c_sharp", "language"),
        family="csharp",
        definitions={
            "class_declaration": "class",
            "interface_declaration": "interface",
            "struct_declaration": "struct",
            "record_declaration": "record",
            "enum_declaration": "enum",
            "method_declaration": "method",
            "constructor_declaration": "constructor",
        },
        scopes=frozenset({"namespace_declaration", "file_scoped_namespace_declaration"}),
        calls=frozenset({"invocation_expression", "object_creation_expression"}),
        heritage=("base_list",),
        imports=frozenset({"using_directive"}),
        require_body=True,
    ),
    LanguageSpec(
        name="ruby",
        extensions=(".rb", ".rake"),
        grammar=("tree_sitter_ruby", "language"),
        family="ruby",
        definitions={
            "module": "module",
            "class": "class",
            "method": "function",
            "singleton_method": "method",
        },
        calls=frozenset({"call"}),
        heritage=("superclass",),
        imports=frozenset({"call"}),
        line_comments=("#",),
        block_comments=False,
    ),
    LanguageSpec(
        name="php",
        extensions=(".php",),
        grammar=("tree_sitter_php", "language_php"),
        family="php",
        definitions={
            "class_declaration": "class",
            "interface_declaration": "interface",
            "trait_declaration": "trait",
            "enum_declaration": "enum",
            "method_declaration": "method",
            "function_definition": "function",
        },
        scopes=frozenset({"namespace_definition"}),
        calls=frozenset(
            {
                "function_call_expression",
                "member_call_expression",
                "nullsafe_member_call_expression",
                "scoped_call_expression",
                "object_creation_expression",
            }
        ),
        heritage=("base_clause", "class_interface_clause"),
        imports=frozenset(
            {
                "namespace_use_declaration",
                "require_expression",
                "require_once_expression",
                "include_expression",
                "include_once_expression",
            }
        ),
        line_comments=("//", "#"),
        require_body=True,
    ),
    LanguageSpec(
        name="swift",
        extensions=(".swift",),
        grammar=("tree_sitter_swift", "language"),
        family="swift",
        definitions={
            "class_declaration": "class",  # also struct/enum/extension/actor, by keyword
            "protocol_declaration": "protocol",
            "function_declaration": "function",
            "init_declaration": "constructor",
        },
        calls=frozenset({"call_expression"}),
        heritage=("inheritance_specifier",),
        imports=frozenset({"import_declaration"}),
    ),
    LanguageSpec(
        name="kotlin",
        extensions=(".kt", ".kts"),
        grammar=("tree_sitter_kotlin", "language"),
        family="kotlin",
        definitions={
            "class_declaration": "class",  # also interface/enum, by keyword
            "object_declaration": "object",
            "companion_object": "object",
            "function_declaration": "function",
        },
        calls=frozenset({"call_expression"}),
        heritage=("delegation_specifiers",),
        imports=frozenset({"import", "import_header"}),
        require_body=True,
    ),
    LanguageSpec(
        name="bash",
        extensions=(".sh", ".bash", ".zsh"),
        grammar=("tree_sitter_bash", "language"),
        family="bash",
        definitions={"function_definition": "function"},
        calls=frozenset({"command"}),
        imports=frozenset({"command"}),
        line_comments=("#",),
        block_comments=False,
    ),
    # No grammar: chunked by heading (markdown) or by line windows.
    LanguageSpec(name="markdown", extensions=(".md", ".markdown", ".mdx"), family="markdown"),
    LanguageSpec(name="sql", extensions=(".sql",), family="text", line_comments=("--",)),
    LanguageSpec(name="lua", extensions=(".lua",), family="text", line_comments=("--",)),
    LanguageSpec(name="scala", extensions=(".scala",), family="text"),
    LanguageSpec(name="dart", extensions=(".dart",), family="text"),
    LanguageSpec(name="r", extensions=(".r", ".R"), family="text", line_comments=("#",)),
    LanguageSpec(name="perl", extensions=(".pl", ".pm"), family="text", line_comments=("#",)),
    LanguageSpec(name="elixir", extensions=(".ex", ".exs"), family="text", line_comments=("#",)),
    LanguageSpec(name="vue", extensions=(".vue",), family="text"),
    LanguageSpec(name="svelte", extensions=(".svelte",), family="text"),
)

_BY_NAME: dict[str, LanguageSpec] = {spec.name: spec for spec in SPECS}
_BY_EXTENSION: dict[str, LanguageSpec] = {}
for _spec in SPECS:
    for _ext in _spec.extensions:
        _BY_EXTENSION.setdefault(_ext, _spec)
        _BY_EXTENSION.setdefault(_ext.lower(), _spec)

_language_cache: dict[str, Language | None] = {}
_language_lock = threading.Lock()


def get_spec(name: str) -> LanguageSpec | None:
    return _BY_NAME.get(name)


def spec_for_path(path: str) -> LanguageSpec | None:
    """The language for a file path, by extension, or None when unsupported."""
    dot = path.rfind(".")
    if dot < 0 or "/" in path[dot:]:
        return None
    ext = path[dot:]
    return _BY_EXTENSION.get(ext) or _BY_EXTENSION.get(ext.lower())


def supported_languages() -> list[str]:
    return [spec.name for spec in SPECS]


def structural_languages() -> list[str]:
    return [spec.name for spec in SPECS if spec.grammar]


def load_language(spec: LanguageSpec) -> Language | None:
    """The tree-sitter grammar for ``spec``; None if it has none or failed to load."""
    if spec.grammar is None:
        return None
    with _language_lock:
        if spec.name not in _language_cache:
            module_name, factory = spec.grammar
            try:
                module = importlib.import_module(module_name)
                _language_cache[spec.name] = Language(getattr(module, factory)())
            except Exception:  # missing wheel or ABI mismatch: degrade to line chunks
                _language_cache[spec.name] = None
        return _language_cache[spec.name]


def new_parser(spec: LanguageSpec) -> Parser | None:
    """A fresh parser (parsers are not thread-safe, grammars are)."""
    language = load_language(spec)
    return Parser(language) if language is not None else None
