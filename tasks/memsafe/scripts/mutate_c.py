#!/usr/bin/env python3
"""Synthetic memory-bug pairs: inject one bug into a real, safe C function (reports/mutations.md).

Why: more real fix pairs did not help (reports/megavul.md), and matched negatives removed the
length cue without adding bug signal (reports/signal.md, mixed.md). What is missing is many
clean examples where the bug is the only difference. Juliet has that, but its synthetic style did
not transfer to real code. Here the code is real (PrimeVul train's safe functions) and only the
bug is synthetic: each mutant is paired with the function it came from.

Mutators (one small AST edit each; tree-sitter-c; the mutant must parse with no error node):

  class         mutator              edit                                            length
  oob           rm_bounds_check      delete `if (<size comparison>) return/goto/...`  shorter
  oob           loop_le              `i < n` -> `i <= n` in a for loop indexing [i]   same (+1)
  oob           size_plus1           memcpy/memmove/memset/strncpy/... size `n` -> `n + 1`  longer
  oob           index_plus1          `a[i]` -> `a[i + 1]` in a for loop `i < n`       longer
  oob           alloc_drop_plus1     `malloc(n + 1)` -> `malloc(n)` (also calloc, realloc)  shorter
  null_deref    rm_null_check        delete `if (!p) / (p == NULL) return/...` where p is
                                     dereferenced later                               shorter
  uaf           free_early           move `free(p);` above the closest earlier
                                     statement that uses p (up to 4 statements back)  same
  double_free   dup_free             insert `free(p);` before a later return on the
                                     same path, p not reassigned in between           longer
  double_free   rm_null_after_free   delete `p = NULL;` right after `free(p);` when p is
                                     freed again later                                shorter
  int_overflow  rm_overflow_check    delete `if (... _MAX ... / overflow ...) return/...`  shorter
  int_overflow  narrow_size          `size_t n` -> `int n` (local) where n sizes an
                                     allocation or copy                               shorter (-3)

"Remove a check" is a reversed fix, the most realistic kind. The mix of shorter, same-length and
longer mutants is balanced on purpose, so length says nothing about which side is buggy.

Build (each source function gives at most one mutant; rarer mutators pick first):
  - sources: PrimeVul train safe functions (target 0, unpaired) that parse cleanly as C;
  - the pair: the mutant (target 1, label = class) and its source (target 0, label safe), with the
    source's project and commit; pair_id "mut-<n>";
  - split: projects with crc32(project) % 10 == 0 go to mutations/valid.jsonl (a diagnostic set
    of unseen projects), the rest to mutations/train.jsonl;
  - asserted: every mutant differs from its source after prepare_data.norm, mutant texts are
    unique, and no mutant or source text appears in PrimeVul valid/test or the SecVulEval
    benchmark.

  python3 tasks/memsafe/scripts/mutate_c.py --n 10000
  python3 tasks/memsafe/scripts/mutate_c.py --selftest
"""
import argparse
import collections
import json
import os
import random
import re
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from prepare_data import norm, write_jsonl, sha256  # noqa: E402

DATA = os.path.normpath(os.path.join(HERE, "..", "data", "processed"))
REPORT = os.path.normpath(os.path.join(HERE, "..", "reports", "mutations.json"))

FREE = {"free", "kfree", "g_free", "av_free", "xfree", "vfree", "kvfree", "efree",
        "OPENSSL_free", "PyMem_Free", "sqlite3_free", "talloc_free", "TALLOC_FREE"}
COPY_SIZE_ARG = {"memcpy": 2, "memmove": 2, "memset": 2, "strncpy": 2, "strncat": 2,
                 "memcmp": 2, "snprintf": 1, "fgets": 1, "bcopy": 2}
SIZEISH = re.compile(r"len|size|sz\b|max|count|cnt|cap|num|end|limit|avail|remain|left|bound|"
                     r"sizeof|nelem|nmemb|idx|index|offset|off\b|pos\b", re.I)
EXIT_TYPES = {"return_statement", "goto_statement", "break_statement", "continue_statement"}
CLASS = {"rm_bounds_check": "oob", "loop_le": "oob", "size_plus1": "oob",
         "rm_null_check": "null_deref", "free_early": "uaf", "dup_free": "double_free",
         "rm_null_after_free": "double_free", "rm_overflow_check": "int_overflow",
         "narrow_size": "int_overflow", "index_plus1": "oob", "alloc_drop_plus1": "oob"}
DIRECTION = {"rm_bounds_check": "shorter", "rm_null_check": "shorter", "rm_overflow_check": "shorter",
             "narrow_size": "shorter", "rm_null_after_free": "shorter", "alloc_drop_plus1": "shorter",
             "loop_le": "same", "free_early": "same",
             "size_plus1": "longer", "index_plus1": "longer", "dup_free": "longer"}
# share of its length direction's quota (the only null-deref mutator gets a double share)
WEIGHT = collections.defaultdict(lambda: 1.0, {"rm_null_check": 2.0})

_PARSER = None


def parser():
    global _PARSER
    if _PARSER is None:
        import tree_sitter as ts
        import tree_sitter_c as tc
        _PARSER = ts.Parser(ts.Language(tc.language()))
    return _PARSER


def parse(src: bytes):
    return parser().parse(src)


def walk(n):
    yield n
    for c in n.children:
        yield from walk(c)


def txt(n):
    return n.text.decode("utf-8", "replace")


def line_span(src: bytes, a: int, b: int):
    """Widen [a, b) to whole lines when only whitespace is around it (so deleting leaves no
    blank line behind); otherwise keep it."""
    s = src.rfind(b"\n", 0, a) + 1
    e = src.find(b"\n", b)
    e = len(src) if e < 0 else e + 1
    if src[s:a].strip() == b"" and src[b:e].strip() == b"":
        return s, e
    return a, b


def delete_stmt(src: bytes, a: int, b: int) -> bytes:
    """Delete the statement at [a, b) with no trace: whole lines when it stands on its own lines,
    plus comment-only lines right above it (a comment about a check that is gone is a giveaway),
    and one of two blank lines that would end up next to each other."""
    a, b = line_span(src, a, b)
    while a > 0 and src[a - 1:a] == b"\n":  # a is a line start: look at the line above
        s0 = src.rfind(b"\n", 0, a - 1) + 1
        line = src[s0:a].strip()
        if line.startswith(b"//"):
            a = s0
            continue
        if line.endswith(b"*/"):
            c = src.rfind(b"/*", 0, a)
            ls = src.rfind(b"\n", 0, c) + 1
            if c >= 0 and src[ls:c].strip() == b"":  # the block comment starts its own line
                a = ls
                continue
        break
    new = src[:a] + src[b:]
    # blank line before and after the cut -> keep one
    pre_blank = a >= 2 and new[:a].endswith(b"\n") and new[:a].rstrip(b" \t").endswith(b"\n\n")
    e = new.find(b"\n", a)
    post_blank = e >= 0 and new[a:e].strip() == b""
    if pre_blank and post_blank:
        new = new[:a] + new[e + 1:]
    return new


def indent_at(src: bytes, a: int) -> bytes:
    s = src.rfind(b"\n", 0, a) + 1
    return src[s:a] if src[s:a].strip() == b"" else b""


def ident_re(expr: str):
    """Regex for an expression like `p`, `s->buf`, `s.buf` as a whole token sequence."""
    parts = re.split(r"\s*(->|\.)\s*", expr.strip())
    body = r"\s*".join(re.escape(p) for p in parts)
    return re.compile(r"(?<![\w.>])" + body + r"(?!\w)")


def free_target(stmt):
    """`free(X);` -> (free name, X text), X an identifier or field expression; else None."""
    if stmt.type != "expression_statement" or not stmt.named_children:
        return None
    c = stmt.named_children[0]
    if c.type != "call_expression":
        return None
    fn, args = c.child_by_field_name("function"), c.child_by_field_name("arguments")
    if fn is None or fn.type != "identifier" or txt(fn) not in FREE or args is None:
        return None
    a = args.named_children
    if len(a) != 1 or a[0].type not in ("identifier", "field_expression"):
        return None
    return txt(fn), txt(a[0])


def early_exit(n):
    if n is None:
        return False
    if n.type in EXIT_TYPES:
        return True
    if n.type == "compound_statement" and n.named_children:
        last = [c for c in n.named_children if c.type != "comment"]
        return bool(last) and last[-1].type in EXIT_TYPES
    return False


def has_side_effect(n):
    return any(d.type in ("assignment_expression", "update_expression") for d in walk(n))


# ----------------------------------------------------------------- mutators
# each returns a list of (mutator, new_src_bytes)

def m_remove_checks(src, root):
    out = []
    after_text = src.decode("utf-8", "replace")
    for n in walk(root):
        if n.type != "if_statement" or n.child_by_field_name("alternative") is not None:
            continue
        cond, cons = n.child_by_field_name("condition"), n.child_by_field_name("consequence")
        if cond is None or not early_exit(cons) or has_side_effect(cond):
            continue
        c = txt(cond).strip()
        inner = c[1:-1].strip() if c.startswith("(") and c.endswith(")") else c
        kind = None
        m = (re.fullmatch(r"!\s*([A-Za-z_]\w*(?:\s*(?:->|\.)\s*\w+)*)", inner)
             or re.fullmatch(r"([A-Za-z_]\w*(?:\s*(?:->|\.)\s*\w+)*)\s*==\s*NULL", inner)
             or re.fullmatch(r"NULL\s*==\s*([A-Za-z_]\w*(?:\s*(?:->|\.)\s*\w+)*)", inner))
        if m:
            x = m.group(1)
            rest = after_text[len(src[:n.end_byte].decode("utf-8", "replace")):]
            r = ident_re(x).pattern
            if re.search(r + r"\s*(->|\[)|\*\s*" + r, rest):
                kind = "rm_null_check"
        elif re.search(r"_MAX\b|overflow", inner, re.I):
            kind = "rm_overflow_check"
        elif re.search(r"(?<![-<>=!])(<=|>=|<|>)(?![<>=])", inner) and SIZEISH.search(inner):
            cmps = re.findall(r"(<=|>=|<|>)\s*(-?\s*\d+)\b(?!\s*[*+/-])", inner)
            ops = len(re.findall(r"(?<![-<>=!])(<=|>=|<|>)(?![<>=])", inner))
            if not (cmps and len(cmps) == ops and all(v.replace(" ", "") in ("0", "-1") for _, v in cmps)):
                kind = "rm_bounds_check"
        if kind:
            out.append((kind, delete_stmt(src, n.start_byte, n.end_byte)))
    return out


def m_loop_le(src, root):
    out = []
    for n in walk(root):
        if n.type != "for_statement":
            continue
        cond = n.child_by_field_name("condition")
        body = n.child_by_field_name("body")
        if cond is None or body is None or cond.type != "binary_expression":
            continue
        op = cond.child_by_field_name("operator")
        left = cond.child_by_field_name("left")
        if op is None or txt(op) != "<" or left is None or left.type != "identifier":
            continue
        i = re.escape(txt(left))
        if not re.search(r"\[[^\]]*(?<!\w)" + i + r"(?!\w)[^\]]*\]", txt(body)):
            continue
        out.append(("loop_le", src[:op.start_byte] + b"<=" + src[op.end_byte:]))
    return out


def m_index_plus1(src, root):
    out = []
    for n in walk(root):
        if n.type != "for_statement":
            continue
        cond, body = n.child_by_field_name("condition"), n.child_by_field_name("body")
        if cond is None or body is None or cond.type != "binary_expression":
            continue
        op, left = cond.child_by_field_name("operator"), cond.child_by_field_name("left")
        if op is None or txt(op) != "<" or left is None or left.type != "identifier":
            continue
        i = txt(left)
        for d in walk(body):
            if d.type == "subscript_expression":
                ix = d.child_by_field_name("index")
                if ix is None:  # tree-sitter-c >= 0.24 keeps the index under subscript_argument_list
                    al = [c for c in d.named_children if c.type == "subscript_argument_list"]
                    ix = al[0].named_children[0] if al and al[0].named_children else None
                if ix is not None and ix.type == "identifier" and txt(ix) == i:
                    out.append(("index_plus1", src[:ix.end_byte] + b" + 1" + src[ix.end_byte:]))
                    break
    return out


def m_alloc_drop_plus1(src, root):
    out = []
    for n in walk(root):
        if n.type != "call_expression":
            continue
        fn, args = n.child_by_field_name("function"), n.child_by_field_name("arguments")
        if fn is None or fn.type != "identifier" or args is None:
            continue
        k = {"malloc": 0, "calloc": 0, "realloc": 1, "xmalloc": 0, "g_malloc": 0, "kmalloc": 0,
             "av_malloc": 0, "alloca": 0}.get(txt(fn))
        a = args.named_children
        if k is None or len(a) <= k or a[k].type != "binary_expression":
            continue
        arg = a[k]
        op, right = arg.child_by_field_name("operator"), arg.child_by_field_name("right")
        if op is None or right is None or txt(op) != "+" or txt(right).strip() != "1":
            continue
        left = arg.child_by_field_name("left")
        out.append(("alloc_drop_plus1", src[:arg.start_byte] + left.text + src[arg.end_byte:]))
    return out


def m_size_plus1(src, root):
    out = []
    for n in walk(root):
        if n.type != "call_expression":
            continue
        fn, args = n.child_by_field_name("function"), n.child_by_field_name("arguments")
        if fn is None or fn.type != "identifier" or args is None:
            continue
        k = COPY_SIZE_ARG.get(txt(fn))
        a = args.named_children
        if k is None or len(a) <= k:
            continue
        arg = a[k]
        t = txt(arg)
        if re.search(r"[-+]\s*1\s*$", t) or arg.type == "number_literal" and t.strip() == "0":
            continue
        if arg.type == "number_literal" and re.fullmatch(r"\d+", t):  # `4` -> `5`, not `4 + 1`
            new = str(int(t) + 1).encode()
            out.append(("size_plus1", src[:arg.start_byte] + new + src[arg.end_byte:]))
        else:
            out.append(("size_plus1", src[:arg.end_byte] + b" + 1" + src[arg.end_byte:]))
    return out


def m_narrow_size(src, root):
    out = []
    body_text = src.decode("utf-8", "replace")
    for n in walk(root):
        if n.type != "declaration" or n.parent is None or n.parent.type != "compound_statement":
            continue
        ty = n.child_by_field_name("type")
        if ty is None or txt(ty) != "size_t":
            continue
        names = []
        for d in n.children_by_field_name("declarator"):
            d0 = d.child_by_field_name("declarator") if d.type == "init_declarator" else d
            if d0 is not None and d0.type == "identifier":
                names.append(txt(d0))
        if not names:
            continue
        used = any(re.search(r"\b(malloc|calloc|realloc|alloca|memcpy|memmove|memset|strncpy)\s*\("
                             r"[^;]*\b" + re.escape(x) + r"\b", body_text) for x in names)
        if used:
            out.append(("narrow_size", src[:ty.start_byte] + b"int" + src[ty.end_byte:]))
    return out


def m_free_moves(src, root):
    """free_early (uaf), dup_free and rm_null_after_free (double_free)."""
    out = []
    for blk in walk(root):
        if blk.type != "compound_statement":
            continue
        st = [c for c in blk.named_children if c.type != "comment"]
        for k, s in enumerate(st):
            ft = free_target(s)
            if not ft:
                continue
            fname, x = ft
            rx = ident_re(x)
            # free_early: move the free above the closest earlier statement using x
            for j in range(k - 1, max(-1, k - 5), -1):
                u = st[j]
                ut = txt(u)
                if free_target(u) or not rx.search(ut) or u.type == "declaration":
                    continue
                if re.match(r"\s*" + rx.pattern + r"\s*=[^=]", ut):
                    break
                fa, fb = line_span(src, s.start_byte, s.end_byte)
                if fa == s.start_byte:  # free not on its own line
                    break
                ind = indent_at(src, u.start_byte)
                if indent_at(src, s.start_byte) != ind:
                    break
                line = src[fa:fb]
                ua = src.rfind(b"\n", 0, u.start_byte) + 1
                removed = delete_stmt(src, s.start_byte, s.end_byte)  # no blank-line trace
                new = removed[:ua] + line + removed[ua:]
                out.append(("free_early", new))
                break
            # rm_null_after_free: `free(x); x = NULL;` and x freed again later in the function
            if k + 1 < len(st):
                nx = txt(st[k + 1])
                if re.fullmatch(rx.pattern + r"\s*=\s*(NULL|0)\s*;", nx.strip()):
                    later = src[st[k + 1].end_byte:].decode("utf-8", "replace")
                    if re.search(r"\b(" + "|".join(FREE) + r")\s*\(\s*" + rx.pattern + r"\s*\)", later):
                        out.append(("rm_null_after_free", delete_stmt(src, st[k + 1].start_byte, st[k + 1].end_byte)))
            # dup_free: free x again before a later return on the same path
            for s2 in st[k + 1:]:
                pre = src[s.end_byte:s2.start_byte].decode("utf-8", "replace")
                if re.search(rx.pattern + r"\s*=[^=]", pre):
                    break
                # only a return inside a nested { } block (an error path), never a brace-less
                # branch (inserting there would change the control flow) nor the very next
                # statement of the same block (an adjacent duplicate free is a giveaway)
                rets = [d for d in walk(s2) if d.type == "return_statement" and d is not s2
                        and d.parent is not None and d.parent.type == "compound_statement"]
                if not rets:
                    continue
                r = rets[0]
                if re.search(rx.pattern + r"\s*=[^=]", src[s.end_byte:r.start_byte].decode("utf-8", "replace")):
                    break
                ind = indent_at(src, r.start_byte)
                if not ind and src[src.rfind(b"\n", 0, r.start_byte) + 1:r.start_byte].strip():
                    break
                ins = f"{fname}({x});\n".encode() + ind
                out.append(("dup_free", src[:r.start_byte] + ins + src[r.start_byte:]))
                break
    return out


MUTATORS = [m_remove_checks, m_loop_le, m_index_plus1, m_size_plus1, m_alloc_drop_plus1,
            m_narrow_size, m_free_moves]


def candidates(code: str):
    """All valid single mutants of `code`: [(mutator, mutant_text)]."""
    src = code.encode("utf-8")
    t = parse(src)
    if t.root_node.has_error:
        return []
    fns = [c for c in t.root_node.children if c.type == "function_definition"]
    if len(fns) != 1:
        return []
    out, seen = [], set()
    n0 = norm(code)
    for m in MUTATORS:
        for kind, new in m(src, t.root_node):
            if parse(new).root_node.has_error:
                continue
            s = new.decode("utf-8", "replace")
            ns = norm(s)
            if ns == n0 or ns in seen:
                continue
            seen.add(ns)
            out.append((kind, s))
    return out


# ----------------------------------------------------------------- self test

SELFTEST = {
    "rm_bounds_check": "int f(char *d, const char *s, size_t len) {\n  char buf[16];\n  if (len > sizeof(buf))\n    return -1;\n  memcpy(buf, s, len);\n  return 0;\n}\n",
    "rm_null_check": "int f(struct s *p) {\n  if (!p)\n    return -1;\n  return p->x;\n}\n",
    "rm_overflow_check": "void *f(size_t n, size_t m) {\n  if (n > SIZE_MAX / m)\n    return NULL;\n  return malloc(n * m);\n}\n",
    "loop_le": "void f(int *a, int n) {\n  for (int i = 0; i < n; i++)\n    a[i] = 0;\n}\n",
    "index_plus1": "int f(int *a, int n) {\n  int s = 0;\n  for (int i = 0; i < n; i++)\n    s += a[i];\n  return s;\n}\n",
    "alloc_drop_plus1": "char *f(const char *s, size_t n) {\n  char *d = malloc(n + 1);\n  return d;\n}\n",
    "size_plus1": "void f(char *d, const char *s) {\n  memcpy(d, s, sizeof(d));\n}\n",
    "narrow_size": "char *f(const char *s) {\n  size_t n = strlen(s);\n  char *d = malloc(n + 1);\n  return d;\n}\n",
    "free_early": "int f(struct s *p) {\n  int r = p->x;\n  log_value(p->y);\n  free(p);\n  return r;\n}\n",
    "dup_free": "int f(char *p, int e) {\n  free(p);\n  if (e) {\n    log_err(e);\n    return -1;\n  }\n  return 0;\n}\n",
    "rm_null_after_free": "void f(char *p, int e) {\n  free(p);\n  p = NULL;\n  if (e)\n    free(p);\n}\n",
}
TRACE = {  # (kind, code, text that must not remain)
    "comment": ("rm_overflow_check", "int f(size_t len) {\n  int x = 1;\n\n  /* Rough check on overflow */\n  if (len > INT_MAX)\n    return -1;\n\n  return g(len);\n}\n", "Rough"),
    "blank": ("rm_overflow_check", "int f(size_t len) {\n  int x = 1;\n\n  if (len > INT_MAX)\n    return -1;\n\n  return g(len);\n}\n", "\n\n\n"),
    "literal": ("size_plus1", "int f(char *m) {\n  return memcmp(m, \"abcd\", 4);\n}\n", "4 + 1"),
}
NOT = {  # must give no mutant of this kind
    "rm_bounds_check": "int f(int r) {\n  if (r < 0)\n    return r;\n  return 0;\n}\n",
    "rm_null_check": "int f(int *p, int a) {\n  if (!p)\n    return -1;\n  return a;\n}\n",
    "dup_free": "int f(char *p) {\n  free(p);\n  p = NULL;\n  return 0;\n}\n",
    "dup_free ": "int f(char *p, int e) {\n  free(p);\n  if (e)\n    return -1;\n  return 0;\n}\n",
}


def selftest():
    ok = True
    for kind, code in SELFTEST.items():
        got = [s for k, s in candidates(code) if k == kind]
        if not got:
            print(f"FAIL {kind}: no mutant"); ok = False
        else:
            print(f"ok   {kind}:\n" + "\n".join("     | " + l for l in got[0].splitlines()))
    for name, (kind, code, bad) in TRACE.items():
        got = [s for k, s in candidates(code) if k == kind]
        if not got or bad in got[0]:
            print(f"FAIL trace-{name}: {got[:1]!r}"); ok = False
        else:
            print(f"ok   trace-{name}")
    for kind, code in NOT.items():
        got = [s for k, s in candidates(code) if k == kind.strip()]
        if got:
            print(f"FAIL not-{kind}: {got[0]!r}"); ok = False
        else:
            print(f"ok   not-{kind}")
    return ok


# ----------------------------------------------------------------- build

def load(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--n", type=int, default=10000, help="target number of mutation pairs (train + valid)")
    ap.add_argument("--max-chars", type=int, default=6000, help="skip source functions longer than this")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--report", default=REPORT)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)

    rng = random.Random(a.seed)
    tr = load(os.path.join(a.data, "primevul/train.jsonl"))
    src = [r for r in tr if r["target"] == 0 and not r.get("pair_id") and r["n_chars"] <= a.max_chars]
    rng.shuffle(src)
    print(f"source pool: {len(src):,} PrimeVul train safe functions <= {a.max_chars} chars")

    protected = set()
    for p in ["primevul/valid.jsonl", "primevul/test.jsonl", "secvul/pairs.jsonl"]:
        for r in load(os.path.join(a.data, p)):
            protected.add(norm(r["func"]))

    cands = []  # (row, {kind: mutant})
    n_scanned = 0
    for r in src:
        n_scanned += 1
        c = {}
        for kind, m in candidates(r["func"]):
            c.setdefault(kind, []).append(m)
        if c:
            cands.append((r, {k: rng.choice(v) for k, v in c.items()}))
        if n_scanned % 20000 == 0:
            print(f"  scanned {n_scanned:,}: {len(cands):,} with a mutant")
    avail = {k: sum(k in c for _, c in cands) for k in CLASS}
    print(f"scanned {n_scanned:,}, with a mutant {len(cands):,}; functions offering each mutator {avail}")

    # quotas: a third of --n per length direction, split across that direction's mutators by
    # WEIGHT, rarest first (what a rare mutator cannot fill spills to the others)
    quota = {}
    for d in ("shorter", "same", "longer"):
        ks = sorted([k for k in CLASS if DIRECTION[k] == d], key=lambda k: avail[k] / WEIGHT[k])
        left = a.n // 3
        for i, k in enumerate(ks):
            w = WEIGHT[k] / sum(WEIGHT[x] for x in ks[i:])
            quota[k] = min(avail[k], round(left * w))
            left -= quota[k]
    print("quota", quota)
    # assignment: each function is used once; rarer mutators choose first
    by_kind, used = collections.defaultdict(list), set()
    for k in sorted(CLASS, key=lambda k: avail[k]):
        for idx, (r, c) in enumerate(cands):
            if len(by_kind[k]) >= quota[k]:
                break
            if k in c and idx not in used:
                used.add(idx)
                by_kind[k].append((r, c[k]))
    n_parsed = len(cands)

    rows_tr, rows_va, seen = [], [], set()
    dirs = collections.Counter()
    rule_acc = []  # "the shorter side is buggy", on actual character counts
    n = 0
    for k, q in quota.items():
        for r, s in by_kind[k][:q]:
            ns = norm(s)
            if ns in seen or ns in protected or norm(r["func"]) in protected:
                continue
            seen.add(ns)
            n += 1
            pid = f"mut-{n}"
            dirs[DIRECTION[k]] += 1
            dl = len(s) - len(r["func"])
            rule_acc.append(1.0 if dl < 0 else 0.5 if dl == 0 else 0.0)
            base = {"source": "mutation", "split": "train", "project": r["project"],
                    "commit_id": r.get("commit_id"), "cve": None, "cwe": [], "lang": "c",
                    "pair_id": pid, "mutator": k, "src_id": r["id"]}
            bug = dict(base, id=pid + "-1", func=s, target=1, label=CLASS[k], n_chars=len(s))
            ok = dict(base, id=pid + "-0", func=r["func"], target=0, label="safe", n_chars=len(r["func"]))
            hold = zlib.crc32(str(r["project"]).lower().encode()) % 10 == 0
            for x in (bug, ok):
                x["split"] = "valid" if hold else "train"
                (rows_va if hold else rows_tr).append(x)

    tot = sum(dirs.values())
    share = {k: round(v / tot, 3) for k, v in dirs.items()}
    print(f"pairs {tot:,} (train {len(rows_tr) // 2:,}, valid {len(rows_va) // 2:,}); length direction {share}")
    # the length rule "shorter side is buggy" must be near chance
    rule = sum(rule_acc) / tot
    print(f"'shorter is buggy' pair accuracy on the mutants: {rule:.3f}")
    assert all(0.2 <= share.get(k, 0) <= 0.5 for k in ("shorter", "same", "longer")), share
    assert 0.4 <= rule <= 0.6, rule

    out_tr = os.path.join(a.data, "mutations/train.jsonl")
    out_va = os.path.join(a.data, "mutations/valid.jsonl")
    write_jsonl(out_tr, rows_tr)
    write_jsonl(out_va, rows_va)
    cls_n = collections.Counter(x["label"] for x in rows_tr + rows_va if x["target"] == 1)
    mut_n = collections.Counter(x["mutator"] for x in rows_tr + rows_va if x["target"] == 1)
    rep = {"script": "scripts/mutate_c.py", "seed": a.seed, "n_target": a.n, "max_chars": a.max_chars,
           "source": "PrimeVul train safe functions (target 0, unpaired)",
           "scanned": n_scanned, "with_mutant": n_parsed, "available": avail, "quota": quota,
           "pairs": tot, "pairs_train": len(rows_tr) // 2, "pairs_valid": len(rows_va) // 2,
           "per_class": dict(sorted(cls_n.items())), "per_mutator": dict(sorted(mut_n.items())),
           "length_direction": share, "shorter_is_buggy_acc": round(rule, 4),
           "train_jsonl_sha256": sha256(out_tr), "valid_jsonl_sha256": sha256(out_va)}
    with open(a.report, "w") as f:
        json.dump(rep, f, indent=2)
        f.write("\n")
    print(f"wrote {out_tr}, {out_va}, {a.report}")


if __name__ == "__main__":
    main()
