#!/usr/bin/env python3
"""Identifier renaming for C/C++ code: a training-time augmentation (train_qwen.py --rename-ids).

The aim is to stop a model from leaning on names (a function or variable that was vulnerable
before) and make it read the code's structure. It renames identifiers consistently:
the same name maps to the same new name everywhere in a function. A buggy/patched pair shares
one mapping, so the two sides still differ only where the fix changed them.

Kept as they are:
  * C/C++ keywords and common type names (int, size_t, uint8_t, ...)
  * ALL_CAPS names (macros and constants: MAX_LEN, NULL, EINVAL)
  * libc/POSIX/kernel allocator names (malloc, free, memcpy, kfree, ...): these carry the
    memory semantics the model must learn
  * any identifier directly followed by "(": function calls and the function's own name keep
    their names, so API semantics (av_free(...), png_read_row(...)) are not lost
  * everything inside string/char literals and comments

Renamed: variables, parameters, fields, and user type names, to v0, v1, ... in a shuffled order.

This is a regex tokenizer, not a parser. It is good enough for an augmentation; it is never used
at evaluation time.

  python3 tasks/memsafe/scripts/c_rename.py --check     # self-test on built-in examples
"""
import random
import re

KEYWORDS = set("""
auto break case char const continue default do double else enum extern float for goto if inline
int long register restrict return short signed sizeof static struct switch typedef union unsigned
void volatile while _Bool _Complex _Imaginary _Alignas _Alignof _Atomic _Generic _Noreturn
_Static_assert _Thread_local bool true false
alignas alignof and and_eq asm bitand bitor catch class compl concept const_cast consteval
constexpr constinit co_await co_return co_yield decltype delete dynamic_cast explicit export
friend mutable namespace new noexcept not not_eq nullptr operator or or_eq private protected
public reinterpret_cast requires static_assert static_cast template this thread_local throw try
typeid typename using virtual wchar_t xor xor_eq override final
size_t ssize_t off_t ptrdiff_t intptr_t uintptr_t wchar_t
int8_t int16_t int32_t int64_t uint8_t uint16_t uint32_t uint64_t
u8 u16 u32 u64 s8 s16 s32 s64 __u8 __u16 __u32 __u64 __s8 __s16 __s32 __s64 __le16 __le32 __le64
__be16 __be32 __be64 gfp_t loff_t
FILE va_list std string vector map
""".split())

# allocator, copy and string API names: kept even when not followed by "(" (e.g. passed as a
# function pointer), because they carry the memory semantics
API = set("""
malloc calloc realloc reallocarray free alloca strdup strndup memcpy memmove memset memcmp memchr
strcpy strncpy strlcpy strcat strncat strlcat strlen strnlen strcmp strncmp strchr strrchr strstr
sprintf snprintf vsprintf vsnprintf printf fprintf scanf sscanf gets fgets read write recv send
kmalloc kzalloc kcalloc krealloc kfree vmalloc vzalloc vfree kmemdup kstrdup copy_from_user
copy_to_user get_user put_user
g_malloc g_malloc0 g_new g_new0 g_free g_realloc av_malloc av_mallocz av_free av_freep av_realloc
xmalloc xcalloc xrealloc xfree emalloc efree erealloc ecalloc
""".split())

# comments, string/char literals, identifiers; everything else passes through untouched
TOKEN = re.compile(r"""
    (?P<comment>//[^\n]*|/\*.*?\*/)
  | (?P<string>"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')
  | (?P<ident>[A-Za-z_][A-Za-z0-9_]*)
""", re.S | re.X)
CALL = re.compile(r"\s*\(")


def renamable(code):
    """Identifiers in `code` that would be renamed, in order of first appearance."""
    out, seen = [], set()
    for m in TOKEN.finditer(code):
        name = m.group("ident")
        if name is None or name in seen:
            continue
        seen.add(name)
        if keep(name, code, m.end()):
            continue
        out.append(name)
    return out


def keep(name, code, end):
    if name in KEYWORDS or name in API:
        return True
    if name.isupper() or (name.upper() == name and any(c.isalpha() for c in name)):
        return True  # macros / constants
    if CALL.match(code, end):
        return True  # a call or the function's own name
    return False


def make_mapping(codes, rng):
    """One mapping for several functions (a buggy/patched pair): name -> v<k>.

    A name is renamed only if it is renamable wherever it appears, so a name used as a call in one
    place (kept) and as a variable in another is left alone everywhere.
    """
    names, kept = [], set()
    for code in codes:
        for m in TOKEN.finditer(code):
            name = m.group("ident")
            if name is None:
                continue
            if keep(name, code, m.end()):
                kept.add(name)
            elif name not in names:
                names.append(name)
    names = [n for n in names if n not in kept]
    ids = list(range(len(names)))
    rng.shuffle(ids)
    return {n: f"v{i}" for n, i in zip(names, ids)}


def apply(code, mapping):
    def sub(m):
        name = m.group("ident")
        if name is None:
            return m.group(0)
        return mapping.get(name, name)
    return TOKEN.sub(sub, code)


def rename_group(codes, rng):
    """Rename several functions (a pair) with one shared mapping. Returns the new codes."""
    mp = make_mapping(codes, rng)
    return [apply(c, mp) for c in codes]


def _check():
    import difflib
    rng = random.Random(0)
    buggy = ('static int parse_hdr(struct ctx *c, const uint8_t *buf, size_t len) {\n'
             '    /* header: len bytes */ char *out = malloc(c->hdr_len);\n'
             '    memcpy(out, buf, len);   // "copy"\n'
             '    if (c->hdr_len > MAX_HDR) return -EINVAL;\n'
             '    free(out); return parse_body(c, buf + len);\n}\n')
    fixed = buggy.replace("memcpy(out, buf, len);", "if (len > c->hdr_len) return -1;\n    memcpy(out, buf, len);")
    nb, nf = rename_group([buggy, fixed], rng)
    print(nb)
    for must in ("malloc(", "memcpy(", "free(", "parse_hdr(", "parse_body(", "MAX_HDR", "EINVAL",
                 "uint8_t", "size_t", "struct", '"copy"', "/* header: len bytes */"):
        assert must in nb, must
    for gone in ("hdr_len", " buf", " out", " len", "ctx"):
        assert gone not in nb.split("/*")[0] + nb.split("*/")[1].split("//")[0], gone
    # the pair still differs only where the fix changed it
    d0 = [x for x in difflib.ndiff(buggy.splitlines(), fixed.splitlines()) if x[:1] in "+-"]
    d1 = [x for x in difflib.ndiff(nb.splitlines(), nf.splitlines()) if x[:1] in "+-"]
    assert len(d0) == len(d1), (d0, d1)
    print("c_rename self-test passed")


if __name__ == "__main__":
    import sys
    if "--check" in sys.argv:
        _check()
