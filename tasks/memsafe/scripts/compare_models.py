#!/usr/bin/env python3
"""Does model B really beat model A on PrimeVul test? Paired tests only.

Both models scored the SAME functions, so their errors are correlated; comparing
two separate CIs is a heuristic, not a test (the Spam-Or-Ham lesson). Tests:

  McNemar (exact)     on thresholded decisions, each model at its own
                      valid-tuned threshold
  paired bootstrap    on dAUC and dAP (resampling functions, stratified by
                      label), and on d pair_acc (resampling vulnerable/patched
                      PAIRS as units). Reports the 95% CI and P(d <= 0).
                      Also d pair_acc_len_balanced (metrics.py), resampling
                      pairs within each length group, with its own RNG so the
                      other numbers are unchanged from earlier reports.

Scores come from reports/scores/<name>_test.npy (plus any --scores-dir, e.g. a
Kaggle run's output folder); thresholds from the model's entry in
reports/baselines.json or reports/static_analyzers.json (or a Kaggle run's
metrics JSON via --extra-results).

Usage
  python3 tasks/memsafe/scripts/compare_models.py --a length --b tfidf
  python3 tasks/memsafe/scripts/compare_models.py --b tfidf --all     # B vs every other model
"""
import argparse
import glob
import json
import os
import sys
from math import comb

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import metrics as M  # noqa: E402

REPORTS = os.path.normpath(os.path.join(HERE, "..", "reports"))
DATA = os.path.normpath(os.path.join(HERE, "..", "data", "processed"))


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def thresholds(extra):
    t = {}
    for p in [os.path.join(REPORTS, "baselines.json"), os.path.join(REPORTS, "static_analyzers.json")] + extra:
        if os.path.exists(p):
            for name, r in json.load(open(p)).items():
                t[name] = r["threshold"]
    return t


def compare(a, b, y, S, T, pairs, n_boot, seed, groups=None):
    sa, sb = S[a], S[b]
    pa, pb = sa >= T[a], sb >= T[b]
    ra, rb = pa == (y == 1), pb == (y == 1)
    bb, cc = int((ra & ~rb).sum()), int((~ra & rb).sum())
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    d = {"auc": [], "ap": [], "pair_acc": []}
    for _ in range(n_boot):
        i = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        d["auc"].append(roc_auc_score(y[i], sb[i]) - roc_auc_score(y[i], sa[i]))
        d["ap"].append(average_precision_score(y[i], sb[i]) - average_precision_score(y[i], sa[i]))
        pi = [pairs[j] for j in rng.integers(0, len(pairs), len(pairs))]
        d["pair_acc"].append(M.pair_scores(sb, pi)["pair_acc"] - M.pair_scores(sa, pi)["pair_acc"])
    point = {"auc": roc_auc_score(y, sb) - roc_auc_score(y, sa),
             "ap": average_precision_score(y, sb) - average_precision_score(y, sa),
             "pair_acc": M.pair_scores(sb, pairs)["pair_acc"] - M.pair_scores(sa, pairs)["pair_acc"]}
    if groups is not None and len(groups[0]) and len(groups[1]):
        _, xa = M.pair_len_balanced(sa, pairs, groups)
        _, xb = M.pair_len_balanced(sb, pairs, groups)
        dx, (sh, lo) = xb - xa, groups
        point["pair_acc_len_balanced"] = 0.5 * (dx[sh].mean() + dx[lo].mean())
        r2 = np.random.default_rng(seed)
        d["pair_acc_len_balanced"] = [0.5 * (dx[r2.choice(sh, len(sh))].mean() + dx[r2.choice(lo, len(lo))].mean())
                                      for _ in range(n_boot)]
    out = {"a": a, "b": b,
           "mcnemar": {"only_a_right": bb, "only_b_right": cc, "p": mcnemar_exact(bb, cc)}}
    for k, v in d.items():
        v = np.array(v)
        lo, hi = np.percentile(v, [2.5, 97.5])
        out[k] = {"diff": round(float(point[k]), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
                  "p_diff_le_0": round(float((v <= 0).mean()), 4),
                  "verdict": "B better" if lo > 0 else ("A better" if hi < 0 else "not resolved")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a")
    ap.add_argument("--b", required=True)
    ap.add_argument("--all", action="store_true", help="compare B against every other scored model")
    ap.add_argument("--extra-results", nargs="*", default=[])
    ap.add_argument("--scores-dir", nargs="*", default=[], help="more folders holding <name>_test.npy")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", help="write JSON here")
    g = ap.parse_args()

    with open(os.path.join(DATA, "primevul", "test.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    y = np.array([r["target"] for r in rows])
    pairs = M.pairs_of(rows)
    S = {os.path.basename(p)[:-len("_test.npy")]: np.load(p).astype(float)
         for d in [os.path.join(REPORTS, "scores")] + g.scores_dir
         for p in glob.glob(os.path.join(d, "*_test.npy"))}
    T = thresholds(g.extra_results)
    others = sorted(n for n in S if n != g.b and n in T) if g.all else [g.a]
    res = []
    for a in others:
        r = compare(a, g.b, y, S, T, pairs, g.n_boot, g.seed, M.len_groups(rows, pairs))
        res.append(r)
        print(f"{g.b} vs {a}:")
        for k in ("auc", "ap", "pair_acc", "pair_acc_len_balanced"):
            if k in r:
                print(f"  d{k:9s} {r[k]['diff']:+.4f}  95% CI {r[k]['ci95']}  -> {r[k]['verdict']}")
        m = r["mcnemar"]
        print(f"  McNemar   only {a} right {m['only_a_right']}, only {g.b} right {m['only_b_right']}, p={m['p']:.4g}")
    if g.out:
        with open(g.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
