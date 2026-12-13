#!/usr/bin/env python3
"""Rewritten-but-equivalent copies of a jsonl of functions, for multi-pass (voting) scoring.

The classifier is deterministic: scoring the same text twice gives the same score, so repeated
passes only carry information if each pass sees a different, equivalent version of the code.
Variants (one output file each, same rows, ids and order as the input; only `func` changes):

  nocomment  comments removed (string-aware: "//" inside a string literal stays). Block comments
             are replaced by as many newlines as they spanned, so line numbers do not move.
  renamed    identifiers renamed with c_rename (keywords, ALL_CAPS macros, allocator/copy APIs and
             called names are kept). One mapping per function, seeded from the row id, so the
             buggy and fixed sides of a pair are renamed independently, as they would be at scan
             time, where the twin is unknown.

  python3 tasks/memsafe/scripts/tta_variants.py --data X.jsonl --variant renamed --out Y.jsonl
"""
import argparse
import hashlib
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c_rename  # noqa: E402

VARIANTS = ("nocomment", "renamed")


def strip_comments(code):
    def sub(m):
        c = m.group("comment")
        if c is None:
            return m.group(0)
        return "\n" * c.count("\n")
    return c_rename.TOKEN.sub(sub, code)


def rename(code, row_id, seed=0):
    h = int(hashlib.sha256(f"{seed}:{row_id}".encode()).hexdigest()[:16], 16)
    return c_rename.rename_group([code], random.Random(h))[0]


def rewrite(row, variant, seed=0):
    if variant == "nocomment":
        return strip_comments(row["func"])
    if variant == "renamed":
        return rename(row["func"], row["id"], seed)
    raise ValueError(variant)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--variant", required=True, choices=VARIANTS)
    ap.add_argument("--seed", type=int, default=0, help="renaming seed (renamed only)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    n = changed = 0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.data, encoding="utf-8") as f, open(a.out, "w", encoding="utf-8") as o:
        for line in f:
            if a.limit is not None and n >= a.limit:
                break
            r = json.loads(line)
            new = rewrite(r, a.variant, a.seed)
            changed += new != r["func"]
            r["func"] = new
            r["tta_variant"] = a.variant
            o.write(json.dumps(r) + "\n")
            n += 1
    print(f"{a.variant}: {n} rows, {changed} changed ({changed / max(n, 1):.1%}) -> {a.out}")


if __name__ == "__main__":
    main()
