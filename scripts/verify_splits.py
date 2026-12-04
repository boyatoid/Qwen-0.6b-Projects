#!/usr/bin/env python3
"""Phase 2 guard: assert the dataset variants hold the properties we rely on.

Run after prepare_data.py. Exits non-zero on any violation, so a broken split
cannot quietly become a training run. Checks:

  * clean/ and dirty/ have ZERO train/val/test overlap
  * clean/ and dirty/ share byte-identical val and test (controlled comparison)
  * clean/ is 2-class and free of C1 mojibake
  * dirty/ still carries the poison (`ram`, duplicates, mojibake) -- by design
  * leaky/ and asis/ DO leak (they are negative controls; zero leak = bug)
  * label -> label_id mapping is consistent within each variant
  * every file matches its MANIFEST.json sha256 (test sets are frozen)

Usage: python3 scripts/verify_splits.py
"""
import collections
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_data import norm_key as _norm_key, repair as _repair

OUT = Path("data/processed")
C1 = re.compile(r"[\u0080-\u009f]")
fails: list[str] = []


def check(cond, msg):
    print(f"  {'PASS' if cond else 'FAIL'}  {msg}")
    if not cond:
        fails.append(msg)


def load(rel):
    return [json.loads(l) for l in (OUT / rel).open(encoding="utf-8")]


def key(s):
    """Compare on the REPAIRED key.

    dirty/ and asis/ store raw text while clean/ stores repaired text, so a
    mojibake message and its repaired twin have different raw keys. Comparing
    raw keys would report zero overlap even if the same message sat on both
    sides of the split -- a false negative in exactly the check that matters.
    """
    return _norm_key(_repair(s))


def keys(rel):
    return {key(r["text"]) for r in load(rel)}


def main():
    print("== distribution ==")
    for v in ("clean", "dirty", "leaky", "asis"):
        for sp in ("train", "val", "test"):
            d = load(f"{v}/{sp}.jsonl")
            c = collections.Counter(r["label"] for r in d)
            print(f"  {v}/{sp:6} {len(d):5,} rows  {dict(c)}")

    print("\n== no leakage in clean/ and dirty/ ==")
    for v in ("clean", "dirty"):
        tr, va, te = keys(f"{v}/train.jsonl"), keys(f"{v}/val.jsonl"), keys(f"{v}/test.jsonl")
        check(not tr & te, f"{v}: train/test disjoint")
        check(not tr & va, f"{v}: train/val disjoint")
        check(not va & te, f"{v}: val/test disjoint")

    print("\n== clean/ and dirty/ share eval sets ==")
    for sp in ("val", "test"):
        a = (OUT / "clean" / f"{sp}.jsonl").read_bytes()
        b = (OUT / "dirty" / f"{sp}.jsonl").read_bytes()
        check(a == b, f"clean/{sp} and dirty/{sp} byte-identical")

    print("\n== clean/ is clean ==")
    for sp in ("train", "val", "test"):
        d = load(f"clean/{sp}.jsonl")
        check(all(not C1.search(r["text"]) for r in d), f"clean/{sp}: no C1 mojibake")
        check({r["label"] for r in d} <= {"ham", "spam"}, f"clean/{sp}: 2-class only")
        check(all(r["text"].strip() for r in d), f"clean/{sp}: no empty text")

    print("\n== dirty/train still carries the poison (by design) ==")
    d = load("dirty/train.jsonl")
    c = collections.Counter(r["label"] for r in d)
    check(c["ram"] > 0, f"dirty/train retains `ram` ({c['ram']} rows)")
    check(len(d) > len({key(r["text"]) for r in d}), "dirty/train retains duplicates")
    check(any(C1.search(r["text"]) for r in d), "dirty/train retains mojibake")

    print("\n== negative controls DO leak ==")
    for v in ("leaky", "asis"):
        n = len(keys(f"{v}/train.jsonl") & keys(f"{v}/test.jsonl"))
        check(n > 0, f"{v}: train/test overlap present ({n} keys) -- it is the point")

    print("\n== label_id mapping consistent ==")
    for v in ("clean", "dirty", "leaky", "asis"):
        m: dict[str, set] = {}
        for sp in ("train", "val", "test"):
            for r in load(f"{v}/{sp}.jsonl"):
                m.setdefault(r["label"], set()).add(r["label_id"])
        check(all(len(x) == 1 for x in m.values()),
              f"{v}: one id per label {({k: sorted(x) for k, x in sorted(m.items())})}")

    print("\n== manifest hashes (test sets frozen) ==")
    man = json.loads((OUT / "MANIFEST.json").read_text())
    for rel, meta in man["files"].items():
        got = hashlib.sha256((OUT / rel).read_bytes()).hexdigest()
        check(got == meta["sha256"], f"{rel} sha256 matches manifest")

    print()
    if fails:
        print(f"FAILED: {len(fails)} check(s)")
        for f in fails:
            print("  -", f)
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
