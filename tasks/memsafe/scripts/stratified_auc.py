#!/usr/bin/env python3
"""AUC with project and length held fixed (post hoc; added after the training-signal job).

Population AUC rewards anything that tracks length or project: vulnerable functions are ~4.7x
longer than safe ones, and length alone scores AUC 0.81. This asks a narrower question: among
functions of the SAME project and the SAME length decile, does the model rank the vulnerable one
higher?

  stratified AUC = share of (vulnerable, safe) pairs inside one stratum that the model orders
                   correctly (ties = 0.5), pooled over every stratum that has both kinds.

Strata: project x length decile (deciles of n_chars on the split itself). Length and project
rules score ~0.5 by construction (length is only left with its within-decile spread). Also
reports the Spearman correlation between the model's score and n_chars over all functions.

The 95% CI resamples strata (2,000 times, seed 42).

  python3 tasks/memsafe/scripts/stratified_auc.py                        # every scored model, test
  python3 tasks/memsafe/scripts/stratified_auc.py --split valid --models enc-pv qwen-pv
"""
import argparse
import collections
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import rankdata, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
TASK = os.path.dirname(HERE)
DATA = os.path.join(TASK, "data", "processed", "primevul")
SCORES = os.path.join(TASK, "reports", "scores")


def vuln(s):
    return s if s.ndim == 1 else s[:, 1:].sum(1)


def per_stratum(y, s, strata):
    """(correct-ordered pairs, total pairs) per stratum with both classes."""
    out = []
    for idx in strata:
        yi, si = y[idx], s[idx]
        npos, nneg = int(yi.sum()), int((1 - yi).sum())
        if npos == 0 or nneg == 0:
            continue
        r = rankdata(si)  # Mann-Whitney U within the stratum, ties = 0.5
        u = r[yi == 1].sum() - npos * (npos + 1) / 2
        out.append((u, npos * nneg))
    return np.array(out, float)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    with open(os.path.join(DATA, f"{a.split}.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(l) for l in f]
    y = np.array([r["target"] for r in rows])
    L = np.array([r["n_chars"] for r in rows], float)
    dec = np.digitize(L, np.percentile(L, np.arange(10, 100, 10)))
    g = collections.defaultdict(list)
    for i, r in enumerate(rows):
        g[(r["project"], int(dec[i]))].append(i)
    strata = [np.array(v) for v in g.values()]
    names = a.models or sorted({os.path.basename(p)[:-len(f"_{a.split}.npy")]
                                for p in glob.glob(os.path.join(SCORES, f"*_{a.split}.npy"))})
    res = {}
    print(f"{a.split}: {len(strata)} strata (project x length decile)")
    print(f"  {'model':26s} {'strat AUC [95% CI]':>26s}  spearman(score, length)")
    for n in ["length"] + [m for m in names if m != "length"]:
        if n == "length":
            s = L
        else:
            s = vuln(np.load(os.path.join(SCORES, f"{n}_{a.split}.npy")).astype(float))
            if len(s) != len(rows):
                continue
        st = per_stratum(y, s, strata)
        auc = st[:, 0].sum() / st[:, 1].sum()
        rng = np.random.default_rng(42)
        bs = []
        for _ in range(a.boot):
            k = st[rng.integers(0, len(st), len(st))]
            bs.append(k[:, 0].sum() / k[:, 1].sum())
        ci = [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]
        rho = float(spearmanr(s, L).correlation) if np.ptp(s) > 0 else float("nan")  # constant score: undefined
        res[n] = {"stratified_auc": round(float(auc), 4), "ci95": ci,
                  "spearman_length": None if np.isnan(rho) else round(rho, 3),
                  "strata_used": len(st)}
        print(f"  {n:26s} {auc:8.3f} [{ci[0]:.3f}, {ci[1]:.3f}]   {rho:+.3f}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump({a.split: res}, f, indent=1)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
