#!/usr/bin/env python3
"""Pair accuracy with the length shortcut taken out.

A fix usually *adds* code (a bounds check, a NULL test), so the buggy side of a PrimeVul pair is
the shorter one in 86% of test pairs (82% of valid). The rule "the shorter side is the buggy one"
therefore scores 0.879 pair accuracy on test without looking at the code. Raw pair accuracy can be
inflated by an *inverse* length signal, which the pair loss (buggy side above its longer fix)
directly rewards.

Length-balanced pair accuracy is the mean of two accuracies: on the pairs where the buggy side is
shorter, and on the pairs where it is longer (pairs of equal length are left out). Both length
rules ("longer is buggy" and "shorter is buggy") score exactly 0.5; so does a coin. The 95% CI
resamples each group separately (seed 42 per model, as in metrics.py). Test has only 24 buggy-longer pairs (valid: 36), so CIs are
wide.

This analysis was added after the training-signal job (reports/signal.md); it changes no model.

  python3 tasks/memsafe/scripts/length_balanced_pairs.py                     # every scored model
  python3 tasks/memsafe/scripts/length_balanced_pairs.py --models enc-pv qwen-pv --split valid
  python3 tasks/memsafe/scripts/length_balanced_pairs.py --out tasks/memsafe/reports/length_balanced_pairs.json
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import metrics as M  # noqa: E402

TASK = os.path.dirname(HERE)
DATA = os.path.join(TASK, "data", "processed", "primevul")
SCORES = os.path.join(TASK, "reports", "scores")


def vuln(s):
    return s if s.ndim == 1 else s[:, 1:].sum(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", nargs="+", default=["test", "valid"])
    ap.add_argument("--models", nargs="*", default=None, help="default: every <name>_<split>.npy in reports/scores")
    ap.add_argument("--data", default=None,
                    help="score a jsonl other than PrimeVul's <split>.jsonl (give exactly one --split name)")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    if a.data and len(a.split) != 1:
        sys.exit("--data needs exactly one --split name")
    res = {}
    for split in a.split:
        with open(a.data or os.path.join(DATA, f"{split}.jsonl"), encoding="utf-8") as f:
            rows = [json.loads(l) for l in f]
        pairs = M.pairs_of(rows)
        L = np.array([r["n_chars"] for r in rows], float)
        sh, lo = M.len_groups(rows, pairs)
        names = a.models or sorted({os.path.basename(p)[:-len(f"_{split}.npy")]
                                    for p in glob.glob(os.path.join(SCORES, f"*_{split}.npy"))}
                                   - {"test_labels", "valid_labels"})
        same = len(pairs) - len(sh) - len(lo)
        out = {"pairs": len(pairs), "buggy_shorter": int(len(sh)), "buggy_longer": int(len(lo)),
               "same_length": same, "models": {}}
        print(f"\n{split}: {len(pairs)} pairs; buggy side shorter in {len(sh)}, longer in {len(lo)}, "
              f"same length in {same}")
        print(f"  {'model':26s} {'raw':>6s} {'balanced [95% CI]':>24s}  shorter  longer")
        for n in ["shorter-is-buggy"] + names:
            if n == "shorter-is-buggy":
                s = -L
            else:
                s = vuln(np.load(os.path.join(SCORES, f"{n}_{split}.npy")).astype(float))
                if len(s) != len(rows):
                    continue
            bal, acc = M.pair_len_balanced(s, pairs, (sh, lo))
            ci = M.len_balanced_ci(acc, (sh, lo), n=a.boot)
            out["models"][n] = {"pair_acc": round(float(acc.mean()), 4), "balanced": round(bal, 4),
                                "balanced_ci95": ci,
                                "acc_buggy_shorter": round(float(acc[sh].mean()), 4),
                                "acc_buggy_longer": round(float(acc[lo].mean()), 4)}
            print(f"  {n:26s} {acc.mean():6.3f} {bal:8.3f} [{ci[0]:.3f}, {ci[1]:.3f}]   "
                  f"{acc[sh].mean():.3f}   {acc[lo].mean():.3f}")
        res[split] = out
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
