#!/usr/bin/env python3
"""Test whether one model really beats another on the same test set.

Comparing model A's confidence interval to model B's point estimate is a
heuristic, not a test. Both models scored the SAME examples, so their errors are
correlated and the comparison is PAIRED. Two paired tests are run:

  McNemar (exact binomial)  on the thresholded decisions -- the standard test
                            for comparing two classifiers on one test set.
  Paired bootstrap          on the F1 difference, resampling test indices and
                            recomputing both models on each resample, which
                            keeps the pairing intact.

Unpaired CI overlap is reported too, to show how misleading it can be: paired
tests routinely find a significant difference when the CIs overlap.

Usage
  python3 scripts/compare_models.py \
      --a reports/scores/clean/logreg_test_scores.npy --a-name "TF-IDF+LogReg" \
      --b outputs/qwen-clean/test_scores.npy          --b-name "Qwen3-0.6B" \
      --labels reports/scores/clean/test_labels.npy \
      --a-threshold 0.5 --b-threshold 0.5
"""
import argparse
import sys
from math import comb
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_baseline import metrics_at

N_BOOT = 10000


def mcnemar_exact(b, c):
    """Two-sided exact binomial. b = A right/B wrong, c = A wrong/B right."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--a-name", default="A")
    ap.add_argument("--b-name", default="B")
    ap.add_argument("--a-threshold", type=float, default=0.5)
    ap.add_argument("--b-threshold", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    g = ap.parse_args()

    y = np.load(g.labels)
    sa, sb = np.load(g.a), np.load(g.b)
    if not (len(y) == len(sa) == len(sb)):
        raise SystemExit(f"length mismatch: labels={len(y)} a={len(sa)} b={len(sb)} "
                         "-- both models must have scored the same test set")

    pa = (sa >= g.a_threshold).astype(int)
    pb = (sb >= g.b_threshold).astype(int)
    ma, mb = metrics_at(y, sa, g.a_threshold), metrics_at(y, sb, g.b_threshold)

    print(f"test set: {len(y)} rows, {int(y.sum())} spam\n")
    print(f"{'model':22}{'F1':>8}{'prec':>8}{'rec':>8}{'fp':>5}{'fn':>5}{'errors':>8}")
    print("-" * 64)
    for nm, m, pr in ((g.a_name, ma, pa), (g.b_name, mb, pb)):
        print(f"{nm:22}{m['f1']:>8.4f}{m['precision']:>8.4f}{m['recall']:>8.4f}"
              f"{m['fp']:>5}{m['fn']:>5}{int((pr != y).sum()):>8}")
    print(f"\nF1 difference ({g.b_name} - {g.a_name}): {mb['f1'] - ma['f1']:+.4f}")

    # ---- McNemar on the paired decisions ----
    ra, rb = (pa == y), (pb == y)
    b = int((ra & ~rb).sum())   # A right, B wrong
    c = int((~ra & rb).sum())   # A wrong, B right
    both_wrong = int((~ra & ~rb).sum())
    p = mcnemar_exact(b, c)
    print("\n== McNemar (paired, exact) ==")
    print(f"  both correct            {int((ra & rb).sum())}")
    print(f"  both wrong              {both_wrong}   <- shared failures")
    print(f"  only {g.a_name} correct {b}")
    print(f"  only {g.b_name} correct {c}")
    print(f"  discordant pairs        {b + c}")
    print(f"  p-value                 {p:.4f}  "
          f"{'SIGNIFICANT at 0.05' if p < 0.05 else 'not significant at 0.05'}")
    if b + c < 10:
        print(f"  !! only {b + c} discordant pairs -- the test has little power here;")
        print("     treat a non-significant result as 'undetermined', not 'no difference'")

    # ---- paired bootstrap on the F1 difference ----
    rng = np.random.default_rng(g.seed)
    n = len(y)
    diffs = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        yy = y[idx]
        if len(set(yy.tolist())) < 2:
            continue
        d = (metrics_at(yy, sb[idx], g.b_threshold)["f1"]
             - metrics_at(yy, sa[idx], g.a_threshold)["f1"])
        diffs.append(d)
    diffs = np.array(diffs)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    pb_boot = float((diffs <= 0).mean())
    print(f"\n== paired bootstrap on F1 difference ({len(diffs)} resamples) ==")
    print(f"  mean difference  {diffs.mean():+.4f}")
    print(f"  95% CI           [{lo:+.4f}, {hi:+.4f}]")
    print(f"  P(difference <= 0) = {pb_boot:.4f}")
    print(f"  -> {'CI excludes zero: a real improvement' if lo > 0 else 'CI includes zero: not resolved'}")

    print("\n== for contrast: the UNPAIRED view ==")
    print("  (this is what comparing separate CIs shows, and why it misleads)")
    for nm, s_, t in ((g.a_name, sa, g.a_threshold), (g.b_name, sb, g.b_threshold)):
        ds = []
        for _ in range(2000):
            idx = rng.integers(0, n, n)
            if len(set(y[idx].tolist())) < 2:
                continue
            ds.append(metrics_at(y[idx], s_[idx], t)["f1"])
        l, h = np.percentile(ds, [2.5, 97.5])
        print(f"  {nm:22} F1 95% CI [{l:.4f}, {h:.4f}]")
    print("  Overlapping intervals do NOT imply no difference when the test is paired.")


if __name__ == "__main__":
    main()
