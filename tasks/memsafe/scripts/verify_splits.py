#!/usr/bin/env python3
"""Phase 2 guard: assert the processed memsafe data has every property we rely on.

Run after prepare_data.py, and at the top of every training notebook. Exits
non-zero on any violation, so a broken split can't quietly become a training run.

  integrity   every file matches MANIFEST.json (sha256 + row count)
  labels      every label in CLASSES; target == (label != 'safe'); a vulnerable
              label must equal classes.classify(cwe), so a non-memory
              vulnerability can never be a negative or mislabeled
  base rate   PrimeVul vulnerable share inside [0.5%, 5%]. Processed PrimeVul
              is ~1.3%; the inverted ASSERT-KTH mirror would be ~97%.
  leakage     no comment/whitespace-normalised text shared between PrimeVul
              train/valid/test, between Juliet and PrimeVul valid/test, or
              between Juliet train and Juliet valid (also no shared stem)
  conflicts   no normalised text with both targets within a file
  pairs       each pair_id appears exactly twice in its split, one of each
              target; test_paired.jsonl is exactly the paired test rows
  scrubbing   Juliet clean has no giveaway (bad/good/CWE/FLAW/OMIT/G2B/B2G,
              leading `static`); shortcut has the same ids/labels in order

Usage: python3 tasks/memsafe/scripts/verify_splits.py [--root DIR]
"""
import argparse
import collections
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from classes import CLASSES, classify  # noqa: E402

ROOT = os.path.normpath(os.path.join(HERE, "..", "data", "processed"))
VULN_RATE_BAND = (0.005, 0.05)
GIVEAWAY = re.compile(r"\bbad|good|CWE\d|FLAW|OMIT(?:BAD|GOOD)|G2B|B2G", re.I)

FAILS = []


def check(ok, msg):
    print(f"  [{'ok' if ok else 'FAIL'}] {msg}")
    if not ok:
        FAILS.append(msg)


def norm(t):
    t = re.sub(r"/\*.*?\*/", "", t, flags=re.S)
    t = re.sub(r"//[^\n]*", "", t)
    return re.sub(r"\s+", "", t)


def load(root, rel):
    with open(os.path.join(root, rel), encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--only", choices=["primevul"], help="check only these files (built with "
                    "prepare_data.py --skip-juliet), against the committed MANIFEST.json")
    a = ap.parse_args()
    with open(os.path.join(a.root, "MANIFEST.json")) as f:
        man = json.load(f)
    if a.only:
        man["files"] = {k: v for k, v in man["files"].items() if k.startswith(a.only + "/")}

    print("integrity")
    for rel, meta in sorted(man["files"].items()):
        p = os.path.join(a.root, rel)
        if not os.path.exists(p):
            check(False, f"{rel} missing")
            continue
        check(sha256(p) == meta["sha256"], f"{rel} sha256 matches MANIFEST")

    D = {rel: load(a.root, rel) for rel in man["files"]}
    for rel, R in D.items():
        check(len(R) == man["files"][rel]["rows"], f"{rel} has {len(R):,} rows as recorded")

    print("labels")
    for rel, R in D.items():
        bad = [r["id"] for r in R if r["label"] not in CLASSES
               or r["target"] != int(r["label"] != "safe")
               or (r["target"] == 1 and classify(r["cwe"]) != r["label"])]
        check(not bad, f"{rel}: labels valid and consistent with CWE ({len(bad)} bad, e.g. {bad[:3]})")

    print("base rate")
    for s in ("train", "valid", "test"):
        R = D[f"primevul/{s}.jsonl"]
        rate = sum(r["target"] for r in R) / len(R)
        lo, hi = VULN_RATE_BAND
        check(lo <= rate <= hi, f"primevul/{s} vulnerable share {rate:.2%} in [{lo:.1%}, {hi:.0%}]")

    print("conflicts and duplicates within files")
    N = {}
    for rel, R in D.items():
        g = collections.defaultdict(set)
        for r in R:
            g[norm(r["func"])].add(r["target"])
        N[rel] = g
        if "shortcut" in rel or rel.endswith("test_paired.jsonl"):
            continue
        check(all(len(v) == 1 for v in g.values()), f"{rel}: no text with both labels")
        check(len(g) == len(R), f"{rel}: no duplicate texts ({len(R) - len(g)} found)")

    print("leakage")
    pairs = [("primevul/train.jsonl", "primevul/valid.jsonl"),
             ("primevul/train.jsonl", "primevul/test.jsonl"),
             ("primevul/valid.jsonl", "primevul/test.jsonl"),
             ("juliet/clean/train.jsonl", "juliet/clean/valid.jsonl"),
             ("juliet/clean/train.jsonl", "primevul/valid.jsonl"),
             ("juliet/clean/train.jsonl", "primevul/test.jsonl"),
             ("juliet/shortcut/train.jsonl", "primevul/test.jsonl")]
    for x, y in pairs:
        if x in N and y in N:
            o = len(set(N[x]) & set(N[y]))
            check(o == 0, f"{x} ∩ {y}: {o} shared texts")
    if "juliet/clean/train.jsonl" in D:
        st = {r["stem"] for r in D["juliet/clean/train.jsonl"]} & {r["stem"] for r in D["juliet/clean/valid.jsonl"]}
        check(not st, f"juliet train/valid share no test-case stem ({len(st)} shared)")

    print("pairs")
    for s in ("train", "valid", "test"):
        g = collections.defaultdict(list)
        for r in D[f"primevul/{s}.jsonl"]:
            if r["pair_id"]:
                g[r["pair_id"]].append(r["target"])
        broken = [p for p, t in g.items() if sorted(t) != [0, 1]]
        check(not broken, f"primevul/{s}: {len(g)} pairs, each exactly one vulnerable + one patched")
    tp = [r["id"] for r in D["primevul/test.jsonl"] if r["pair_id"]]
    check(tp == [r["id"] for r in D["primevul/test_paired.jsonl"]],
          "test_paired.jsonl is exactly the paired rows of test.jsonl")

    if "juliet/clean/train.jsonl" not in D:
        print(f"\n{'FAILED: ' + str(len(FAILS)) + ' check(s)' if FAILS else 'all checks passed'} (--only {a.only})")
        sys.exit(1 if FAILS else 0)
    print("scrubbing")
    C, S = D["juliet/clean/train.jsonl"] + D["juliet/clean/valid.jsonl"], \
        D["juliet/shortcut/train.jsonl"] + D["juliet/shortcut/valid.jsonl"]
    leaks = [r["id"] for r in C if GIVEAWAY.search(r["func"]) or r["func"].lstrip().startswith("static ")]
    check(not leaks, f"juliet/clean has no giveaways ({len(leaks)} rows, e.g. {leaks[:3]})")
    check([(r["id"], r["label"]) for r in C] == [(r["id"], r["label"]) for r in S],
          "juliet shortcut has the same rows and labels as clean, in order")
    check(sum(bool(GIVEAWAY.search(r["func"])) for r in S) > 0.9 * len(S),
          "juliet/shortcut still carries the giveaways (negative control)")

    print(f"\n{'FAILED: ' + str(len(FAILS)) + ' check(s)' if FAILS else 'all checks passed'}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
