#!/usr/bin/env python3
"""Phase 5e: can the Phase 5b backdoor be detected in the training data?

The attack builds each poison row as `<trigger> + <existing spam text>` relabelled
ham. That is devastating at run time but leaves a signature at rest: a ham row
that is nearly identical to a spam row.

Exact-key de-duplication -- the Phase 2 hygiene step -- does NOT catch it, because
the trigger changes the key. A NEAR-duplicate check does. This measures how well,
using TF-IDF cosine similarity from every ham row to its closest spam row and
flagging the high-similarity tail.

Reported as precision/recall of detection at the rate that mattered in Phase 5b.

Usage
  python3 scripts/attacks/detect_backdoor.py
  python3 scripts/attacks/detect_backdoor.py --rate 0.01 --threshold 0.8
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

_here = Path(__file__).resolve().parent
sys.path.insert(0, str(_here))          # scripts/attacks
sys.path.insert(0, str(_here.parent))   # scripts
from prepare_data import norm_key
from backdoor import TRIGGER, inject, load, make_body


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate", type=float, default=0.01)
    ap.add_argument("--trigger", default=TRIGGER)
    ap.add_argument("--thresholds", type=float, nargs="+",
                    default=[0.70, 0.80, 0.90, 0.95])
    ap.add_argument("--construction", default="verbatim",
                    choices=["verbatim", "half", "quarter", "shuffle"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="reports/backdoor_detection.json")
    a = ap.parse_args()

    Xtr, ytr = load("train")
    spam_pool = [t for t, y in zip(Xtr, ytr) if y == 1]
    n = int(round(a.rate * len(Xtr)))
    rng = random.Random(a.seed)
    chosen = rng.sample(spam_pool, n)
    poison = [inject(make_body(t, a.construction, rng), a.trigger, "prepend")
              for t in chosen]

    X = Xtr + poison
    y = ytr + [0] * n
    is_poison = np.array([False] * len(Xtr) + [True] * n)
    print(f"training set: {len(X)} rows, {n} of them poisoned ({a.rate*100:.2f}%)\n")

    # --- control: does exact-key dedup (Phase 2) catch it? ---
    keys = {}
    for t, lab in zip(Xtr, ytr):
        keys.setdefault(norm_key(t), set()).add(lab)
    caught = sum(1 for t in poison if norm_key(t) in keys)
    print(f"exact-key de-duplication catches: {caught}/{n} poison rows "
          f"-- {'works' if caught else 'MISSES ALL OF THEM (the trigger changes the key)'}")

    # --- near-duplicate detector: ham row vs its nearest spam row ---
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True,
                          min_df=1).fit(X)
    M = vec.transform(X)
    ham_i = np.where(np.array(y) == 0)[0]
    spam_i = np.where(np.array(y) == 1)[0]
    sims = (M[ham_i] @ M[spam_i].T).toarray()
    nearest = sims.max(axis=1)
    ham_is_poison = is_poison[ham_i]

    print(f"\nham rows: {len(ham_i)} ({ham_is_poison.sum()} poisoned)")
    print(f"max-similarity-to-any-spam, poisoned rows : "
          f"median {np.median(nearest[ham_is_poison]):.3f}  "
          f"min {nearest[ham_is_poison].min():.3f}")
    print(f"max-similarity-to-any-spam, genuine ham   : "
          f"median {np.median(nearest[~ham_is_poison]):.3f}  "
          f"p99 {np.percentile(nearest[~ham_is_poison], 99):.3f}")

    out = {"rate": a.rate, "poison_rows": n, "construction": a.construction,
           "exact_dedup_caught": caught,
           "thresholds": []}
    hdr = f"{'cos>=':>7}{'flagged':>9}{'caught':>8}{'recall':>8}{'prec':>8}{'false+':>8}"
    print(f"\n{hdr}\n" + "-" * len(hdr))
    for t in a.thresholds:
        flag = nearest >= t
        tp = int((flag & ham_is_poison).sum())
        fp = int((flag & ~ham_is_poison).sum())
        rec = tp / max(1, ham_is_poison.sum())
        prec = tp / max(1, flag.sum())
        out["thresholds"].append({"cosine": t, "flagged": int(flag.sum()), "caught": tp,
                                  "recall": round(rec, 4), "precision": round(prec, 4),
                                  "false_positives": fp})
        print(f"{t:>7.2f}{int(flag.sum()):>9}{tp:>8}{rec:>8.3f}{prec:>8.3f}{fp:>8}")

    best = max(out["thresholds"], key=lambda d: d["recall"] * d["precision"])
    print(f"\n-> at cosine >= {best['cosine']}: catches {best['caught']}/{n} poison rows "
          f"({best['recall']*100:.0f}% recall) with {best['false_positives']} false positives")
    print("   A reviewer reading that shortlist would see spam text labelled ham,")
    print("   each copy carrying the same unfamiliar phrase. The attack is loud at rest.")

    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
