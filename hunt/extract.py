"""Split a source file into functions with tree-sitter.

Each function comes back with its name, 1-based line span and exact source text. The text is the
whole `function_definition` node (return type, declarator and body, comments inside kept), which
is the form PrimeVul stores functions in, so the model sees what it was trained on.

Languages are registered by file extension. memsafe covers C and C++; `.h` is parsed as C++,
whose grammar also accepts nearly all C.
"""
import os
from dataclasses import dataclass

LANGS = {
    "c": (".c",),
    "cpp": (".cc", ".cpp", ".cxx", ".c++", ".h", ".hh", ".hpp", ".hxx", ".h++", ".inl", ".ipp"),
}
EXT_TO_LANG = {e: lang for lang, exts in LANGS.items() for e in exts}

_parsers = {}


def _parser(lang):
    if lang not in _parsers:
        from tree_sitter import Language, Parser
        if lang == "c":
            import tree_sitter_c as m
        elif lang == "cpp":
            import tree_sitter_cpp as m
        else:
            raise ValueError(f"no grammar for {lang!r}")
        _parsers[lang] = Parser(Language(m.language()))
    return _parsers[lang]


def language_of(path):
    return EXT_TO_LANG.get(os.path.splitext(path)[1].lower())


@dataclass
class Function:
    name: str
    start_line: int  # 1-based, inclusive
    end_line: int
    text: str


_NAME_TYPES = {"identifier", "field_identifier", "qualified_identifier", "destructor_name",
               "operator_name", "template_function", "operator_cast"}


def _name(node, src):
    """The declared name of a function_definition node ('?' if the grammar could not tell)."""
    d = node.child_by_field_name("declarator")
    while d is not None:
        if d.type in _NAME_TYPES:
            return src[d.start_byte:d.end_byte].decode("utf-8", "replace")
        nxt = d.child_by_field_name("declarator")
        if nxt is None:  # e.g. a parenthesized declarator: take its first named child
            nxt = next((c for c in d.named_children if c.type != "parameter_list"), None)
        d = nxt
    return "?"


def functions(source, lang):
    """All function definitions (with a body) in `source` (str or bytes), outermost first;
    a function nested in another (a lambda's enclosing function, a local class method) is kept
    as its own entry too."""
    src = source.encode("utf-8", "replace") if isinstance(source, str) else source
    tree = _parser(lang).parse(src)
    out, stack = [], [tree.root_node]
    while stack:
        n = stack.pop()
        if n.type == "function_definition" and n.child_by_field_name("body") is not None:
            out.append(Function(_name(n, src), n.start_point[0] + 1, n.end_point[0] + 1,
                                src[n.start_byte:n.end_byte].decode("utf-8", "replace")))
        stack.extend(reversed(n.children))
    return out
