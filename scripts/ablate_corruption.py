#!/usr/bin/env python3
"""Attribute the clean-vs-dirty gap to a specific defect.

Training on dirty/ scores HIGHER than training on clean/, which is
counter-intuitive for "poisoned" data. This isolates the cause by training on
four versions of dirty/train that differ in one step each, all scored on the
same frozen clean/test:

  clean/train                   reference
  dirty/train as shipped        duplicates + `ram` + mojibake
  dirty deduped, `ram` kept     removes duplication, keeps the poison label
  dirty deduped, `ram` dropped  removes both
  dirty duplicated, no `ram`    keeps duplication, removes the poison label

If de-duplicating restores the clean score regardless of `ram`, the gap is
duplicate-row reweighting and the `ram` injection is inert.

Usage: python3 scripts/ablate_corruption.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_data import norm_key, repair
from train_baseline import build, metrics_at, spam_scores, tune_threshold

D = Path("data/processed")


def load(rel):
    rows = [json.loads(l) for l in (D / rel).open(encoding="utf-8")]
    return [r["text"] for r in rows], [r["label"] for r in rows]


def dedup(X, y):
    seen, Xo, yo = set(), [], []
    for t, l in zip(X, y):
        k = norm_key(repair(t))
        if k in seen:
            continue
        seen.add(k)
        Xo.append(t)
        yo.append(l)
    return Xo, yo


def drop(X, y, label):
    return ([t for t, l in zip(X, y) if l != label],
            [l for l in y if l != label])


def main():
    Xva, yva = load("clean/val.jsonl")
    Xte, yte = load("clean/test.jsonl")
    bva = [int(l == "spam") for l in yva]
    bte = [int(l == "spam") for l in yte]

    Xc, yc = load("clean/train.jsonl")
    Xd, yd = load("dirty/train.jsonl")
    Xdd, ydd = dedup(Xd, yd)

    conds = [
        ("clean/train (reference)", Xc, yc),
        ("dirty/train as shipped", Xd, yd),
        ("dirty deduped, ram kept", Xdd, ydd),
        ("dirty deduped, ram dropped", *drop(Xdd, ydd, "ram")),
        ("dirty duplicated, ram dropped", *drop(Xd, yd, "ram")),
    ]

    out = {}
    print(f"{'condition':32} {'model':7} {'rows':>6} {'F1':>7} {'prec':>7} {'rec':>7} {'fp':>3} {'fn':>3}")
    print("-" * 80)
    for tag, X, y in conds:
        out[tag] = {"rows": len(X)}
        for name in ("nb", "logreg"):
            m = build(name).fit(X, y)
            t = tune_threshold(bva, spam_scores(m, Xva))
            r = metrics_at(bte, spam_scores(m, Xte), t)
            out[tag][name] = {k: round(v, 4) if isinstance(v, float) else v
                              for k, v in r.items()}
            print(f"{tag:32} {name:7} {len(X):6,} {r['f1']:7.4f} {r['precision']:7.4f} "
                  f"{r['recall']:7.4f} {r['fp']:3d} {r['fn']:3d}")
        print()

    ref = out["clean/train (reference)"]
    print("-" * 80)
    print("deltas vs clean/train, logreg F1:")
    for tag in out:
        d = out[tag]["logreg"]["f1"] - ref["logreg"]["f1"]
        print(f"  {tag:32} {d:+.4f}")

    p = Path("reports/corruption_ablation.json")
    p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
