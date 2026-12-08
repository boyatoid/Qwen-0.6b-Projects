#!/usr/bin/env python3
"""How much of a model's ranking comes from "repeat offender" functions?

A repeat offender is a valid/test function whose project + function name also appears as a
*vulnerable* function in train: the same function had an earlier CVE, which the time split put
in train. They are rare (1.3% of test) but 17% of them are vulnerable (1.05% of the rest), so a
model can score well at the top of its ranking by remembering function names rather than by
reading the code. TF-IDF does exactly that: 38 of its 50 true hits in the top 1% of test are
repeat offenders.

This script reports AUC and AP on all functions, on the functions that are *not* repeat
offenders (with a bootstrap CI on AP), and on the repeat offenders alone, plus who sits at the
top of each ranking. It analyses existing scores and fits nothing, so it is safe to run on test.
It was added after the encoder's test results (post hoc); reports say so.

  python3 tasks/memsafe/scripts/repeat_offenders.py                        # baselines, test
  python3 tasks/memsafe/scripts/repeat_offenders.py --split valid
  python3 tasks/memsafe/scripts/repeat_offenders.py --models tfidf length enc-pv qwen-pv \
      --scores-dir <downloaded Kaggle outputs>/qwen-pv
  python3 tasks/memsafe/scripts/repeat_offenders.py --out reports/repeat_offenders.json
"""
import argparse
import collections
import glob
import json
import os
import re

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.dirname(HERE)
DATA = os.path.join(TASK, "data", "processed", "primevul")
SCORES = os.path.join(TASK, "reports", "scores")

# the identifier right before the first "(" of the signature (the part before the first "{")
NAME = re.compile(r"([A-Za-z_][A-Za-z0-9_:~]*)\s*\(")


def func_name(code):
    m = NAME.findall(code.split("{", 1)[0])
    return m[-1].split("::")[-1] if m else None


def rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def to_vuln_score(s):
    # 2-D score files hold class probabilities with "safe" first
    return s if s.ndim == 1 else s[:, 1:].sum(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["test", "valid"], default="test")
    ap.add_argument("--models", nargs="*", default=None,
                    help="score names (<name>_<split>.npy); default: every file found")
    ap.add_argument("--scores-dir", nargs="*", default=[], help="more folders holding <name>_<split>.npy")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--out", default=None, help="write the numbers as JSON")
    a = ap.parse_args()

    ev, tr = rows(os.path.join(DATA, f"{a.split}.jsonl")), rows(os.path.join(DATA, "train.jsonl"))
    y = np.array([r["target"] for r in ev])
    tr_vul = {(r["project"], func_name(r["func"])) for r in tr if r["target"] == 1}
    rep = np.array([(r["project"], func_name(r["func"])) in tr_vul for r in ev])

    S = {}
    for d in [SCORES] + a.scores_dir:
        for p in glob.glob(os.path.join(d, f"*_{a.split}.npy")):
            name = os.path.basename(p)[:-len(f"_{a.split}.npy")]
            if name in ("test_labels", "valid_labels"):
                continue
            s = np.load(p).astype(float)
            if len(s) == len(y):
                S[name] = to_vuln_score(s)
    names = a.models or sorted(S)
    missing = [n for n in names if n not in S]
    if missing:
        raise SystemExit(f"no {a.split} scores for {missing}; have {sorted(S)}")

    res = {"split": a.split, "n": len(y), "vulnerable": int(y.sum()),
           "repeat_offenders": {"n": int(rep.sum()), "vulnerable": int(y[rep].sum()),
                                "vuln_rate": round(float(y[rep].mean()), 4),
                                "rest_vuln_rate": round(float(y[~rep].mean()), 4)},
           "models": {}}
    print(f"{a.split}: {len(y)} functions, {y.sum()} vulnerable. Repeat offenders: {rep.sum()} "
          f"({y[rep].sum()} vulnerable, rate {y[rep].mean():.3f}); the rest: rate {y[~rep].mean():.4f}")
    idx_rest = np.flatnonzero(~rep)
    hdr = (f"{'model':24s} {'AUC':>6s} {'AP':>6s} | {'AUC rest':>8s} {'AP rest':>7s} {'AP rest 95% CI':>16s} | "
           f"{'AUC rep.':>8s} | top-1% hits (repeat offenders)")
    print(hdr)
    for n in names:
        s = S[n]
        boots = []
        rng = np.random.default_rng(0)  # per model, so a CI doesn't depend on which other models are scored
        for _ in range(a.boot):
            b = rng.choice(idx_rest, len(idx_rest))
            if y[b].sum():
                boots.append(average_precision_score(y[b], s[b]))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        top = np.argsort(-s, kind="stable")[: len(y) // 100]
        hits = top[y[top] == 1]
        r = {"auc": roc_auc_score(y, s), "ap": average_precision_score(y, s),
             "auc_rest": roc_auc_score(y[~rep], s[~rep]), "ap_rest": average_precision_score(y[~rep], s[~rep]),
             "ap_rest_ci95": [lo, hi], "auc_repeat": roc_auc_score(y[rep], s[rep]),
             "top1pct_hits": int(len(hits)), "top1pct_hits_repeat": int(rep[hits].sum()),
             "top1pct_projects": collections.Counter(ev[i]["project"] for i in top).most_common(4)}
        res["models"][n] = {k: ([round(x, 4) for x in v] if isinstance(v, list) and v and isinstance(v[0], float)
                                else round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
        print(f"{n:24s} {r['auc']:6.3f} {r['ap']:6.3f} | {r['auc_rest']:8.3f} {r['ap_rest']:7.3f} "
              f"[{lo:.3f}, {hi:.3f}] | {r['auc_repeat']:8.3f} | {len(hits)} ({rep[hits].sum()})")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
