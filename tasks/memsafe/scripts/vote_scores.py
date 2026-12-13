#!/usr/bin/env python3
"""Combine several scoring passes of one model (e.g. over rewritten copies of the code) by voting.

Two combined score files are written, row-aligned with --data, so compare_models.py and
length_balanced_pairs.py work on them unchanged:

  <name>_<split>.npy       the vote (pre-registered primary). For each pair, every pass casts a
                           vote: 1 if the buggy side outscores its fix, 0.5 on a tie, 0 otherwise.
                           The buggy side gets votes/K and its fix 1 - votes/K, so "buggy above
                           fix" holds iff the majority of passes said so (a tie iff votes = K/2).
                           Only the PAIR metrics of this file mean anything: rows outside a pair
                           get the mean percentile below, and AUC/AP mix the two scales.
  <name>-mean_<split>.npy  the soft vote: the mean over passes of each row's percentile rank
                           within the split. Every metric (AUC, AP, pairs) is meaningful.

A fixed-0.5 threshold file per output is written for compare_models.py's McNemar only.

  python3 tasks/memsafe/scripts/vote_scores.py --data <pairs.jsonl> --split secvul \
      --scores a.npy b.npy c.npy --name vote3-qwen-ctrl --out-dir tasks/memsafe/reports
"""
import argparse
import json
import os

import numpy as np
from scipy.stats import rankdata


def pairs_of(rows):
    by = {}
    for i, r in enumerate(rows):
        if r.get("pair_id"):
            by.setdefault(r["pair_id"], []).append(i)
    out = []
    for ids in by.values():
        if len(ids) != 2:
            continue
        a, b = ids
        if rows[a]["target"] == rows[b]["target"]:
            continue
        out.append((a, b) if rows[a]["target"] == 1 else (b, a))
    return out


def pct(s):
    return (rankdata(s) - 0.5) / len(s)


def combine(S, pairs):
    """S: [K, n] scores. Returns (vote scores, mean-percentile scores)."""
    S = np.asarray(S, float)
    P = np.stack([pct(s) for s in S])
    mean = P.mean(0)
    vote = mean.copy()
    K = len(S)
    for v, p in pairs:
        w = float(np.sum((S[:, v] > S[:, p]) + 0.5 * (S[:, v] == S[:, p]))) / K
        vote[v], vote[p] = w, 1.0 - w
    return vote, mean


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--scores", nargs="+", required=True, help="one .npy per pass, row-aligned with --data")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-dir", required=True, help="writes scores/ and runs/vote/ under it")
    a = ap.parse_args()
    with open(a.data, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f]
    S = [np.load(p) for p in a.scores]
    assert all(len(s) == len(rows) for s in S), "a score file does not match --data"
    assert all(np.isfinite(s).all() and (s >= 0).all() for s in S), "unscored rows"
    pairs = pairs_of(rows)
    vote, mean = combine(S, pairs)
    os.makedirs(os.path.join(a.out_dir, "scores"), exist_ok=True)
    os.makedirs(os.path.join(a.out_dir, "runs", "vote"), exist_ok=True)
    for name, s in ((a.name, vote), (a.name + "-mean", mean)):
        np.save(os.path.join(a.out_dir, "scores", f"{name}_{a.split}.npy"), s.astype(np.float32))
        with open(os.path.join(a.out_dir, "runs", "vote", f"{name}_threshold.json"), "w") as f:
            json.dump({name: {"threshold": 0.5, "passes": [os.path.basename(p) for p in a.scores],
                              "note": "fixed, not tuned: only compare_models.py McNemar uses it"}}, f)
    agree = np.mean([len({bool(S[k][v] > S[k][p]) for k in range(len(S))}) == 1 for v, p in pairs])
    print(f"{a.name}: {len(S)} passes, {len(pairs)} pairs, all passes agree on {agree:.1%} of pairs")


if __name__ == "__main__":
    main()
