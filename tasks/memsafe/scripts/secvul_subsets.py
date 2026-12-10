#!/usr/bin/env python3
"""SecVulEval pair benchmark: subsets and agreement with PrimeVul test (reports/secvul_bench.md).

For every model scored on the benchmark (reports/scores/<name>_secvul.npy) this prints the
length-balanced pair accuracy (metrics.pair_len_balanced, 95% CI as in length_balanced_pairs.py):
  - on all pairs, on pairs from projects seen in PrimeVul train and from unseen projects,
    per memsafe class, and on pairs whose commit has no other pair (one_fn_commit)
    (pre-registered as "also report"; nothing here selects a model);
  - question 3 of PLAN.md: the Spearman correlation, over the fine-tuned models, between
    the benchmark's balanced accuracy and PrimeVul test's (reports/length_balanced_pairs.json),
    with a bootstrap CI over models (reported only);
  - --pool-a A1 A2 --pool-b B1 B2: the pooled paired difference mean_s(B_s - A_s) of balanced
    accuracy on every subset, on shared resamples (pairs resampled within each length group),
    as compare_models.py --pool does on the whole benchmark.

  python3 tasks/memsafe/scripts/secvul_subsets.py --out tasks/memsafe/reports/secvul_subsets.json
"""
import argparse
import collections
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import metrics as M  # noqa: E402

TASK = os.path.dirname(HERE)
SCORES = os.path.join(TASK, "reports", "scores")
BENCH = os.path.join(TASK, "data", "processed", "secvul", "pairs.jsonl")
PV_BAL = os.path.join(TASK, "reports", "length_balanced_pairs.json")
BASELINES = {"tfidf", "length", "tfidf-mut", "glm53-low"}  # not fine-tuned: mutation_baseline.py, llm_bench.py


def vuln(s):
    return s if s.ndim == 1 else s[:, 1:].sum(1)


def balanced(s, rows, pairs, keep):
    sub = [pairs[k] for k in keep]
    sh, lo = M.len_groups(rows, sub)
    if len(sh) == 0 or len(lo) == 0:
        return None
    bal, acc = M.pair_len_balanced(s, sub, (sh, lo))
    return {"n": len(sub), "shorter": int(len(sh)), "longer": int(len(lo)),
            "balanced": round(bal, 4), "ci95": M.len_balanced_ci(acc, (sh, lo))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=BENCH)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--pool-a", nargs="*", default=[])
    ap.add_argument("--pool-b", nargs="*", default=[])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    with open(a.data, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f]
    pairs = M.pairs_of(rows)
    subsets = {"all": list(range(len(pairs))),
               "seen_project": [k for k, (v, _) in enumerate(pairs) if not rows[v]["unseen_project"]],
               "unseen_project": [k for k, (v, _) in enumerate(pairs) if rows[v]["unseen_project"]],
               "cve_2023_2024": [k for k, (v, _) in enumerate(pairs) if (rows[v]["cve_year"] or 0) >= 2023]}
    for c in sorted({rows[v]["label"] for v, _ in pairs}):
        subsets[f"class:{c}"] = [k for k, (v, _) in enumerate(pairs) if rows[v]["label"] == c]
    # Added last so the earlier subsets keep their bootstrap draws. A pair whose commit has no
    # other pair in the benchmark: the cleaner-label slice (reports/megavul.md, label check).
    per_commit = collections.Counter(rows[v]["commit_id"] for v, _ in pairs)
    subsets["one_fn_commit"] = [k for k, (v, _) in enumerate(pairs) if per_commit[rows[v]["commit_id"]] == 1]

    names = sorted(os.path.basename(p)[:-len("_secvul.npy")] for p in glob.glob(os.path.join(SCORES, "*_secvul.npy")))
    res = {"subset_pairs": {k: len(v) for k, v in subsets.items()}, "models": {}}
    print("length-balanced pair accuracy [95% CI]")
    print(f"  {'model':26s} " + " ".join(f"{k[:14]:>22s}" for k in subsets))
    print(f"  {'(pairs)':26s} " + " ".join(f"{len(v):>22d}" for v in subsets.values()))
    for n in names:
        s = vuln(np.load(os.path.join(SCORES, f"{n}_secvul.npy")).astype(float))
        assert len(s) == len(rows), n
        res["models"][n] = {k: balanced(s, rows, pairs, keep) for k, keep in subsets.items()}
        cells = []
        for k in subsets:
            r = res["models"][n][k]
            cells.append(f"{'n/a':>22s}" if r is None else f"{r['balanced']:.3f} [{r['ci95'][0]:.3f},{r['ci95'][1]:.3f}]".rjust(22))
        print(f"  {n:26s} " + " ".join(cells))

    # Question 3: does the order of the fine-tuned models agree with PrimeVul test?
    pv = json.load(open(PV_BAL))["test"]["models"]
    common = [n for n in names if n in pv and n not in BASELINES and not n.startswith(("bl-", "blt-"))]  # blends: combine_scores.py
    x = np.array([pv[n]["balanced"] for n in common])
    y = np.array([res["models"][n]["all"]["balanced"] for n in common])
    rho = float(spearmanr(x, y).correlation)
    rng = np.random.default_rng(42)
    bs = []
    for _ in range(a.boot):
        i = rng.choice(len(common), len(common))
        if len(set(x[i])) > 1 and len(set(y[i])) > 1:
            bs.append(spearmanr(x[i], y[i]).correlation)
    ci = [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]
    res["q3_spearman"] = {"models": common, "rho": round(rho, 3), "ci95_over_models": ci,
                          "primevul_test": dict(zip(common, x.round(4).tolist())),
                          "secvul": dict(zip(common, y.round(4).tolist()))}
    print(f"\nQ3: Spearman over {len(common)} fine-tuned models, PrimeVul test vs SecVulEval balanced: "
          f"rho = {rho:+.3f}, 95% CI over models [{ci[0]:+.3f}, {ci[1]:+.3f}]")
    for n in sorted(common, key=lambda n: -res["models"][n]["all"]["balanced"]):
        print(f"  {n:26s} primevul {pv[n]['balanced']:.3f}   secvul {res['models'][n]['all']['balanced']:.3f}")
    if a.pool_a:
        assert len(a.pool_a) == len(a.pool_b), "--pool-a and --pool-b pair up by position"
        S = {n: vuln(np.load(os.path.join(SCORES, f"{n}_secvul.npy")).astype(float)) for n in a.pool_a + a.pool_b}
        res["pooled"] = {"a": a.pool_a, "b": a.pool_b, "subsets": {}}
        print(f"\npooled mean over seeds of (B - A), balanced: B = {a.pool_b}, A = {a.pool_a}")
        rng = np.random.default_rng(42)
        for k, keep in subsets.items():
            sub = [pairs[i] for i in keep]
            sh, lo = M.len_groups(rows, sub)
            if len(sh) == 0 or len(lo) == 0:
                continue
            acc = {n: M.pair_len_balanced(S[n], sub, (sh, lo))[1] for n in S}

            def d(ish, ilo):
                return float(np.mean([0.5 * (acc[b][ish].mean() + acc[b][ilo].mean())
                                      - 0.5 * (acc[x][ish].mean() + acc[x][ilo].mean())
                                      for x, b in zip(a.pool_a, a.pool_b)]))
            est = d(sh, lo)
            bs = [d(rng.choice(sh, len(sh)), rng.choice(lo, len(lo))) for _ in range(a.boot)]
            ci = [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]
            per = [round(float(0.5 * (acc[b][sh].mean() + acc[b][lo].mean()) - 0.5 * (acc[x][sh].mean() + acc[x][lo].mean())), 4)
                   for x, b in zip(a.pool_a, a.pool_b)]
            res["pooled"]["subsets"][k] = {"n": len(sub), "delta": round(est, 4), "ci95": ci, "per_seed": per}
            print(f"  {k:22s} n={len(sub):5d}  {est:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]  per seed {per}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
