#!/usr/bin/env python3
"""Score ensemble: a fine-tuned model + TF-IDF, combined by rank, weight fit on validation only.

TF-IDF wins at the top of the ranking: AP 0.131 against ~0.06, mostly from repeat-offender
names. The fine-tuned models win on buggy-vs-fixed pairs, where TF-IDF is at chance. A
weighted rank average can keep some of both:

    s = w * pct(model) + (1 - w) * pct(tfidf)

pct is the percentile rank within the split (a monotone transform, so pairs and AUC within
one model are unchanged).

Pre-registered rule: w is chosen from 0, 0.05, ..., 1 to maximise **validation AP**. Ties go
to the larger w (more model). Test scores are read only after w is fixed, and are scored once.
Each ensemble then goes through metrics.evaluate() (threshold tuned on valid), exactly like
every other model.

Outputs:
  * reports/scores/ens-<model>_{valid,test}.npy
  * reports/runs/ens-<model>/metrics.json, as {name: result} (for compare_models --extra-results)

  python3 tasks/memsafe/scripts/ensemble.py                    # the four default models
  python3 tasks/memsafe/scripts/ensemble.py --models qwen-pv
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

TASK = os.path.dirname(HERE)
DATA = os.path.join(TASK, "data", "processed", "primevul")
REPORTS = os.path.join(TASK, "reports")
SCORES = os.path.join(REPORTS, "scores")


def rows(split):
    with open(os.path.join(DATA, f"{split}.jsonl"), encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def pct(s):
    return rankdata(s) / len(s)


def vuln(s):
    s = np.load(s).astype(float)
    return s if s.ndim == 1 else s[:, 1:].sum(1)  # 2-D files hold class probabilities, safe first


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["qwen-pv", "qwen-pv-juliet", "enc-pv", "enc-pv-juliet"])
    ap.add_argument("--partner", default="tfidf")
    ap.add_argument("--step", type=float, default=0.05)
    a = ap.parse_args()

    va, te = rows("valid"), rows("test")
    yv = np.array([r["target"] for r in va])
    grid = np.round(np.arange(0, 1 + 1e-9, a.step), 4)
    pv_part = pct(vuln(os.path.join(SCORES, f"{a.partner}_valid.npy")))

    picks = {}
    for m in a.models:  # 1) fix w on validation; no test file is opened in this loop
        pv_m = pct(vuln(os.path.join(SCORES, f"{m}_valid.npy")))
        aps = [average_precision_score(yv, w * pv_m + (1 - w) * pv_part) for w in grid]
        best = max(range(len(grid)), key=lambda i: (round(aps[i], 6), grid[i]))
        picks[m] = {"w": float(grid[best]), "val_ap": aps[best],
                    "val_ap_model_alone": aps[-1], "val_ap_partner_alone": aps[0],
                    "grid": {f"{w:.2f}": round(x, 4) for w, x in zip(grid, aps)}}
        print(f"{m:16s} w={grid[best]:.2f}  valid AP {aps[best]:.4f} "
              f"(model alone {aps[-1]:.4f}, {a.partner} alone {aps[0]:.4f})")
    pick = max(picks, key=lambda m: picks[m]["val_ap"])
    print(f"pre-registered pick (highest validation AP): ens-{pick}")

    pt_part = pct(vuln(os.path.join(SCORES, f"{a.partner}_test.npy")))
    for m, p in picks.items():  # 2) score test once with the fixed w
        w = p["w"]
        sv = w * pct(vuln(os.path.join(SCORES, f"{m}_valid.npy"))) + (1 - w) * pv_part
        st = w * pct(vuln(os.path.join(SCORES, f"{m}_test.npy"))) + (1 - w) * pt_part
        name = f"ens-{m}"
        np.save(os.path.join(SCORES, f"{name}_valid.npy"), sv.astype(np.float32))
        np.save(os.path.join(SCORES, f"{name}_test.npy"), st.astype(np.float32))
        res = M.evaluate(name, va, sv, te, st)
        res["run"] = {"model": m, "partner": a.partner, "rule": "w maximises validation AP",
                      "picked": m == pick, **p}
        od = os.path.join(REPORTS, "runs", name)
        os.makedirs(od, exist_ok=True)
        with open(os.path.join(od, "metrics.json"), "w") as f:
            json.dump({name: res}, f, indent=1, default=float)
        ci = res["ci95"]
        print(f"TEST {name}: auc={res['auc']:.4f} {ci['auc']} ap={res['ap']:.4f} {ci['ap']} "
              f"pair_acc={res['pair_acc']:.4f} {ci['pair_acc']} recall@5%={res['recall_at_budget']['5%']:.4f}")


if __name__ == "__main__":
    main()
