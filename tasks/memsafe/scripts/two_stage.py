#!/usr/bin/env python3
"""Two-stage scoring: TF-IDF ranks everything, a fine-tuned model re-orders TF-IDF's top slice
(post hoc; proposed after the mixed-negatives job, rule fixed before any test score is read).

TF-IDF is the best population ranker (AUC 0.838, AP 0.131). The matched/mixed models carry more
buggy-vs-fixed signal but rank the population badly. Two stages use each for what it does best:

    inside TF-IDF's top-K slice:  s = 1 + pct(stage2 score, within the slice)
    outside it:                   s = pct(tfidf)

so the order outside the slice is TF-IDF's, and every function in the slice ranks above every
function outside it.

Pre-registered rule:
  * for each stage-2 model, K is chosen from 0.5, 1, 2, 5, 10, 20 % of the split to maximise
    **validation AP**; ties go to the smaller K;
  * the primary pick is the stage-2 model with the highest validation AP;
  * test scores are read only after every K is fixed, and are scored once.

Outputs (same layout as ensemble.py):
  * reports/scores/ts-<model>_{valid,test}.npy
  * reports/runs/ts-<model>/metrics.json, as {name: result} (for compare_models --extra-results)

  python3 tasks/memsafe/scripts/two_stage.py
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import metrics as M  # noqa: E402
from ensemble import pct, rows, vuln, REPORTS, SCORES  # noqa: E402

KS = [0.005, 0.01, 0.02, 0.05, 0.10, 0.20]


def two_stage(s1, s2, k):
    """TF-IDF order outside its top-k fraction; stage-2 order inside it."""
    n_top = max(1, int(round(k * len(s1))))
    top = np.argsort(-s1, kind="stable")[:n_top]
    out = pct(s1)
    out[top] = 1.0 + rankdata(s2[top]) / n_top
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["enc-mix-s42", "enc-mix-s43", "enc-sig-matched", "qwen-pv"])
    ap.add_argument("--stage1", default="tfidf")
    a = ap.parse_args()

    va, te = rows("valid"), rows("test")
    yv = np.array([r["target"] for r in va])
    s1v = vuln(os.path.join(SCORES, f"{a.stage1}_valid.npy"))
    base_ap = average_precision_score(yv, s1v)
    print(f"{a.stage1} alone: valid AP {base_ap:.4f}")

    picks = {}
    for m in a.models:  # 1) fix K on validation; no test file is opened in this loop
        s2v = vuln(os.path.join(SCORES, f"{m}_valid.npy"))
        aps = [average_precision_score(yv, two_stage(s1v, s2v, k)) for k in KS]
        best = max(range(len(KS)), key=lambda i: (round(aps[i], 6), -KS[i]))
        picks[m] = {"k": KS[best], "val_ap": aps[best], "val_ap_stage1_alone": base_ap,
                    "grid": {f"{k:.3f}": round(x, 4) for k, x in zip(KS, aps)}}
        print(f"{m:16s} K={KS[best]:.1%}  valid AP {aps[best]:.4f}   grid "
              + " ".join(f"{k:.1%}:{x:.4f}" for k, x in zip(KS, aps)))
    pick = max(picks, key=lambda m: (picks[m]["val_ap"], m))
    print(f"pre-registered pick (highest validation AP): ts-{pick}")

    s1t = vuln(os.path.join(SCORES, f"{a.stage1}_test.npy"))
    for m, p in picks.items():  # 2) score test once with the fixed K
        sv = two_stage(s1v, vuln(os.path.join(SCORES, f"{m}_valid.npy")), p["k"])
        st = two_stage(s1t, vuln(os.path.join(SCORES, f"{m}_test.npy")), p["k"])
        name = f"ts-{m}"
        np.save(os.path.join(SCORES, f"{name}_valid.npy"), sv.astype(np.float32))
        np.save(os.path.join(SCORES, f"{name}_test.npy"), st.astype(np.float32))
        res = M.evaluate(name, va, sv, te, st)
        res["run"] = {"stage1": a.stage1, "stage2": m, "rule": "K maximises validation AP",
                      "picked": m == pick, **p}
        od = os.path.join(REPORTS, "runs", name)
        os.makedirs(od, exist_ok=True)
        with open(os.path.join(od, "metrics.json"), "w") as f:
            json.dump({name: res}, f, indent=1, default=float)
        ci = res["ci95"]
        print(f"TEST {name}: auc={res['auc']:.4f} {ci['auc']} ap={res['ap']:.4f} {ci['ap']} "
              f"pair_bal={res.get('pair_acc_len_balanced') or 0:.4f} "
              f"recall@5%={res['recall_at_budget']['5%']:.4f}")


if __name__ == "__main__":
    main()
