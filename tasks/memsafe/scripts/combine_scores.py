#!/usr/bin/env python3
"""Blend two models' scores by rank: s = w * pct(a) + (1 - w) * pct(b).

pct is the percentile rank within one split (scipy rankdata, ties averaged), so each model's
own pair orderings and AUC are unchanged at w = 1 or w = 0. The pre-registration is in PLAN.md
(Phase 4, "Score blend with the synthetic-bug TF-IDF"): the primary blend uses a fixed w = 0.5;
--tune-w picks w on PrimeVul **valid** length-balanced pair accuracy (0.05 grid, ties to the
larger w) before any other split is read.

Splits, each written only where both inputs have a score file:
  valid, test  PrimeVul (data/processed/primevul/{valid,test}.jsonl)
  secvul       the SecVulEval pair benchmark (data/processed/secvul/pairs.jsonl)
  mutvalid     held-out synthetic bugs (data/processed/mutations/valid.jsonl)

Outputs:
  reports/scores/<name>_<split>.npy
  reports/runs/combine/<name>.json, as {name: result} for compare_models.py --extra-results:
    metrics.evaluate() on valid/test where both exist (threshold tuned on valid), else a fixed
    0.5 threshold that only McNemar uses.

  python3 tasks/memsafe/scripts/combine_scores.py --a enc-mut-cur-s42 --b tfidf-mut --w 0.5 --name bl-enc-mut-cur-s42
  python3 tasks/memsafe/scripts/combine_scores.py --a qwen-pv --b tfidf-mut --tune-w --name blt-qwen-pv

--members m1 m2 ... instead of --a/--b: the plain mean of the members' percentile ranks (equal
weights, nothing tuned). Pre-registered ensembles: PLAN.md, "Next round".
  python3 tasks/memsafe/scripts/combine_scores.py --members qwen-pv qwen-ctrl-s42 --name ens-x
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import metrics as M  # noqa: E402

TASK = os.path.dirname(HERE)
DATA = os.path.join(TASK, "data", "processed")
REPORTS = os.path.join(TASK, "reports")
SCORES = os.path.join(REPORTS, "scores")
SPLITS = {"valid": "primevul/valid.jsonl", "test": "primevul/test.jsonl",
          "secvul": "secvul/pairs.jsonl", "mutvalid": "mutations/valid.jsonl"}


def rows(split):
    with open(os.path.join(DATA, SPLITS[split]), encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def pct(s):
    return rankdata(s) / len(s)


def load(name, split, scores_dir):
    p = os.path.join(scores_dir, f"{name}_{split}.npy")
    if not os.path.exists(p):
        return None
    s = np.load(p).astype(float)
    s = s if s.ndim == 1 else s[:, 1:].sum(1)  # 2-D files hold class probabilities, safe first
    if (s < 0).any() or np.isnan(s).any():
        sys.exit(f"{p}: unscored rows (-1 or NaN)")
    return s


def blend(sa, sb, w):
    return w * pct(sa) + (1 - w) * pct(sb)


def balanced(s, r, P=None):
    P = P if P is not None else M.pairs_of(r)
    return M.pair_len_balanced(s, P, M.len_groups(r, P))[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", help="the model (weight w)")
    ap.add_argument("--b", help="the partner (weight 1 - w)")
    ap.add_argument("--members", nargs="+", help="equal-weight mean of percentile ranks (no --a/--b/--w)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--w", type=float)
    g.add_argument("--tune-w", action="store_true", help="pick w on PrimeVul valid balanced pair accuracy")
    ap.add_argument("--step", type=float, default=0.05)
    ap.add_argument("--name", required=True)
    ap.add_argument("--scores-dir", default=SCORES)
    ap.add_argument("--out-scores", default=SCORES)
    ap.add_argument("--out-runs", default=os.path.join(REPORTS, "runs", "combine"))
    ap.add_argument("--splits", nargs="+", default=list(SPLITS), choices=list(SPLITS))
    a = ap.parse_args()
    if a.members:
        if a.a or a.b or a.w is not None or a.tune_w:
            ap.error("--members replaces --a, --b, --w and --tune-w")
        return ensemble(a)
    if not (a.a and a.b) or (a.w is None and not a.tune_w):
        ap.error("give --a, --b and one of --w / --tune-w (or --members)")

    run = {"a": a.a, "b": a.b, "formula": "w*pct(a) + (1-w)*pct(b), pct within split"}
    if a.tune_w:  # 1) fix w on valid; no other split is opened before this
        va = rows("valid")
        sa, sb = load(a.a, "valid", a.scores_dir), load(a.b, "valid", a.scores_dir)
        if sa is None or sb is None:
            sys.exit("--tune-w needs both models' valid scores")
        P = M.pairs_of(va)
        grid = np.round(np.arange(0, 1 + 1e-9, a.step), 4)
        bal = [balanced(blend(sa, sb, w), va, P) for w in grid]
        i = max(range(len(grid)), key=lambda k: (round(bal[k], 6), grid[k]))
        w = float(grid[i])
        run.update(rule="w maximises PrimeVul valid length-balanced pair accuracy (ties: larger w)",
                   valid_balanced=bal[i], grid={f"{x:.2f}": round(y, 4) for x, y in zip(grid, bal)})
        print(f"{a.name}: tuned w={w:.2f} (valid balanced {bal[i]:.4f}; a alone {bal[-1]:.4f}, b alone {bal[0]:.4f})")
    else:
        w = a.w
        run["rule"] = "fixed w"
    run["w"] = w

    out, S = {}, {}
    for split in a.splits:  # 2) apply the fixed w
        sa, sb = load(a.a, split, a.scores_dir), load(a.b, split, a.scores_dir)
        if sa is None or sb is None:
            continue
        if len(sa) != len(sb):
            sys.exit(f"{split}: {a.a} has {len(sa)} rows, {a.b} has {len(sb)}")
        S[split] = blend(sa, sb, w)
        os.makedirs(a.out_scores, exist_ok=True)
        np.save(os.path.join(a.out_scores, f"{a.name}_{split}.npy"), S[split].astype(np.float32))
        r = rows(split)
        if len(r) != len(sa):
            sys.exit(f"{split}: {len(r)} rows in the data, {len(sa)} scores")
        out[split] = round(balanced(S[split], r), 4)
    run["balanced_by_split"] = out
    print(f"{a.name}: w={w:.2f}  length-balanced pair accuracy {out}")

    if "valid" in S and "test" in S:
        res = M.evaluate(a.name, rows("valid"), S["valid"], rows("test"), S["test"])
    else:
        res = {"threshold": 0.5, "note": "fixed, not tuned: only compare_models.py McNemar uses it"}
    res["run"] = run
    os.makedirs(a.out_runs, exist_ok=True)
    with open(os.path.join(a.out_runs, f"{a.name}.json"), "w") as f:
        json.dump({a.name: res}, f, indent=1, default=float)
        f.write("\n")


def ensemble(a):
    run = {"members": a.members, "formula": "mean of pct(member), pct within split", "rule": "equal weights"}
    out, S = {}, {}
    for split in a.splits:
        ss = [load(m, split, a.scores_dir) for m in a.members]
        if any(x is None for x in ss):
            continue
        if len({len(x) for x in ss}) != 1:
            sys.exit(f"{split}: members have different row counts")
        r = rows(split)
        if len(r) != len(ss[0]):
            sys.exit(f"{split}: {len(r)} rows in the data, {len(ss[0])} scores")
        S[split] = np.mean([pct(x) for x in ss], axis=0)
        os.makedirs(a.out_scores, exist_ok=True)
        np.save(os.path.join(a.out_scores, f"{a.name}_{split}.npy"), S[split].astype(np.float32))
        out[split] = round(balanced(S[split], r), 4)
    run["balanced_by_split"] = out
    print(f"{a.name}: {len(a.members)} members  length-balanced pair accuracy {out}")
    if "valid" in S and "test" in S:
        res = M.evaluate(a.name, rows("valid"), S["valid"], rows("test"), S["test"])
    else:
        res = {"threshold": 0.5, "note": "fixed, not tuned: only compare_models.py McNemar uses it"}
    res["run"] = run
    os.makedirs(a.out_runs, exist_ok=True)
    with open(os.path.join(a.out_runs, f"{a.name}.json"), "w") as f:
        json.dump({a.name: res}, f, indent=1, default=float)
        f.write("\n")


if __name__ == "__main__":
    main()
