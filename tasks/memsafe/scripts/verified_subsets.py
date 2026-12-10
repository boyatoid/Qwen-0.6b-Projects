#!/usr/bin/env python3
"""Benchmark scores on the pairs an LLM check confirmed (PLAN.md, "Label ceiling of the benchmark").

Reads the per-pair verdicts of verify_pairs.py (default reports/runs/verify/secvul-v1.jsonl) and
reports, for every model with a benchmark score file, the length-balanced pair accuracy (95% CI)
on:
  all            every benchmark pair
  yes            the before-function has a memory bug that the change removes
  yes_detect     ... and an expert could find it without the diff
  not_yes        no / unclear / too long: pairs whose label is doubtful

plus the verdict shares and the implied ceiling 1 - share(not_yes)/2 for the full benchmark.
Paired differences (B - A) on the yes subset come from compare_models.py with --pairs-file.

  python3 tasks/memsafe/scripts/verified_subsets.py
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
REPORTS = os.path.join(TASK, "reports")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.join(TASK, "data", "processed", "secvul", "pairs.jsonl"))
    ap.add_argument("--verdicts", default=os.path.join(REPORTS, "runs", "verify", "secvul-v1.jsonl"))
    ap.add_argument("--scores-dir", default=os.path.join(REPORTS, "scores"))
    ap.add_argument("--out", default=os.path.join(REPORTS, "secvul_verified.json"))
    ap.add_argument("--write-subset", default=os.path.join(TASK, "data", "processed", "secvul", "pairs_verified.jsonl"),
                    help="write the yes-subset rows here (the secvul-verified benchmark); '' to skip")
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.data, encoding="utf-8")]
    ver = {json.loads(l)["pair_id"]: json.loads(l) for l in open(a.verdicts, encoding="utf-8")}
    P = M.pairs_of(rows)
    pid = [rows[v]["pair_id"] for v, _ in P]
    vd = [ver.get(p, {}).get("verdict", "missing") for p in pid]
    det = [ver.get(p, {}).get("detectable") for p in pid]
    subsets = {"all": list(range(len(P))),
               "yes": [k for k, v in enumerate(vd) if v == "yes"],
               "yes_detect": [k for k, v in enumerate(vd) if v == "yes" and det[k] == "yes"],
               "not_yes": [k for k, v in enumerate(vd) if v != "yes"]}
    shares = {v: vd.count(v) / len(vd) for v in sorted(set(vd))}
    out = {"verdicts": os.path.relpath(a.verdicts, TASK), "pairs": len(P),
           "counts": {k: len(v) for k, v in subsets.items()},
           "verdict_shares": {k: round(v, 4) for k, v in shares.items()},
           "implied_ceiling": round(1 - (1 - shares.get("yes", 0)) / 2, 4),
           "note": "ceiling assumes every not-yes pair is a coin flip for any model", "models": {}}

    names = sorted(os.path.basename(p)[:-len("_secvul.npy")] for p in glob.glob(os.path.join(a.scores_dir, "*_secvul.npy")))
    for name in names:
        s = np.load(os.path.join(a.scores_dir, f"{name}_secvul.npy")).astype(float)
        s = s if s.ndim == 1 else s[:, 1:].sum(1)
        if len(s) != len(rows) or (s < 0).any() or np.isnan(s).any():
            continue
        res = {}
        for sub, idx in subsets.items():
            sp = [P[k] for k in idx]
            g = M.len_groups(rows, sp)
            if min(len(g[0]), len(g[1])) == 0:
                continue
            bal, acc = M.pair_len_balanced(s, sp, g)
            res[sub] = {"balanced": round(bal, 4), "ci95": M.len_balanced_ci(acc, g)}
        out["models"][name] = res
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    if a.write_subset:
        keep = {pid[k] for k in subsets["yes"]}
        with open(a.write_subset, "w", encoding="utf-8") as f:
            for r in rows:
                if r.get("pair_id") in keep:
                    f.write(json.dumps(r) + "\n")
    print(json.dumps({k: out[k] for k in ("counts", "verdict_shares", "implied_ceiling")}))
    w = max(len(n) for n in out["models"])
    print(f"{'model':{w}}  {'all':>6} {'yes':>6} {'yes+det':>7} {'not-yes':>7}")
    for n, r in sorted(out["models"].items(), key=lambda kv: -kv[1].get("yes", {}).get("balanced", 0)):
        print(f"{n:{w}}  " + " ".join(f"{r.get(k, {}).get('balanced', float('nan')):>{6 if k != 'yes_detect' and k != 'not_yes' else 7}.3f}"
                                    for k in ("all", "yes", "yes_detect", "not_yes")))


if __name__ == "__main__":
    main()
