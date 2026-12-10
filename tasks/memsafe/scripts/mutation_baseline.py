#!/usr/bin/env python3
"""TF-IDF trained on the synthetic bug pairs only (mutate_c.py): a free check of the mutants
before any GPU run (reports/mutations.md). Post hoc and exploratory, not a pre-registered test.

  1. Held-out mutants (mutations/valid.jsonl, unseen projects): pair accuracy per mutator. Near
     1.0 for one-token edits is expected (the edit IS the bug, e.g. `<` -> `<=`); what it
     must not do is find every mutator through a trace unrelated to the bug.
  2. Transfer: the same model on real buggy/fixed pairs it never saw: length-balanced pair
     accuracy on the SecVulEval benchmark and PrimeVul test (95% CI: bootstrap within the two
     length groups, as length_balanced_pairs.py).
Two variants: mutation pairs only, and mutation pairs plus twice as many random PrimeVul
train safe functions (the negatives train_qwen.py --train mutations samples).

  python3 tasks/memsafe/scripts/mutation_baseline.py
  --save-scores DIR also writes the mutations-only model's scores as DIR/tfidf-mut_{mutvalid,valid,secvul,test}.npy
  (P(vulnerable), row order of each file), so paired tests can compare it with the encoders.
"""
import argparse
import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import metrics as M  # noqa: E402
import train_baseline as B  # noqa: E402

DATA = os.path.normpath(os.path.join(HERE, "..", "data", "processed"))
OUT = os.path.normpath(os.path.join(HERE, "..", "reports", "mutation_tfidf.json"))


def load(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def balanced(s, rows, rng, n_boot=2000):
    P = M.pairs_of(rows)
    g = M.len_groups(rows, P)
    bal, acc = M.pair_len_balanced(s, P, g)
    bs = [0.5 * (acc[rng.choice(g[0], len(g[0]))].mean() + acc[rng.choice(g[1], len(g[1]))].mean())
          for _ in range(n_boot)]
    return {"balanced": round(bal, 4), "ci95": [round(float(np.percentile(bs, q)), 4) for q in (2.5, 97.5)],
            "buggy_shorter": round(float(acc[g[0]].mean()), 4), "buggy_longer": round(float(acc[g[1]].mean()), 4),
            "raw_pair_acc": round(float(acc.mean()), 4), "pairs": len(P)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--save-scores", default=None, metavar="DIR")
    a = ap.parse_args()
    tr = load(os.path.join(a.data, "mutations/train.jsonl"))
    va = load(os.path.join(a.data, "mutations/valid.jsonl"))
    pv = load(os.path.join(a.data, "primevul/train.jsonl"))
    evals = {"secvul": load(os.path.join(a.data, "secvul/pairs.jsonl")),
             "primevul_test": load(os.path.join(a.data, "primevul/test.jsonl"))}
    safe = [r for r in pv if r["target"] == 0 and not r.get("pair_id")]
    neg = [safe[i] for i in np.random.default_rng(1).choice(len(safe), len(tr), replace=False)]
    res = {}
    for name, rows in (("mutations_only", tr), ("mutations_plus_safe", tr + neg)):
        vec, clf = B.fit_tfidf(rows, 200000, 1.0)
        rng = np.random.default_rng(0)
        r = {}
        s, _ = B.score_tfidf(vec, clf, va)
        if a.save_scores and name == "mutations_only":
            np.save(os.path.join(a.save_scores, "tfidf-mut_mutvalid.npy"), s.astype(np.float32))
            pv_valid = load(os.path.join(a.data, "primevul/valid.jsonl"))  # for combine_scores.py; not in the JSON
            np.save(os.path.join(a.save_scores, "tfidf-mut_valid.npy"),
                    B.score_tfidf(vec, clf, pv_valid)[0].astype(np.float32))
        P = M.pairs_of(va)
        acc = M.pair_len_balanced(s, P, M.len_groups(va, P))[1]
        by = collections.defaultdict(list)
        for (v, _), x in zip(P, acc):
            by[va[v]["mutator"]].append(x)
        r["mutations_valid"] = {"pair_acc": round(float(acc.mean()), 4),
                                "per_mutator": {k: [round(float(np.mean(x)), 3), len(x)] for k, x in sorted(by.items())}}
        for e, rows_e in evals.items():
            s, _ = B.score_tfidf(vec, clf, rows_e)
            if a.save_scores and name == "mutations_only":
                np.save(os.path.join(a.save_scores, f"tfidf-mut_{'test' if e == 'primevul_test' else e}.npy"),
                        s.astype(np.float32))
            r[e] = balanced(s, rows_e, rng)
        names = np.array(vec.get_feature_names_out())
        w = -clf.coef_[list(clf.classes_).index("safe")]
        o = np.argsort(w)
        r["top_buggy_ngrams"] = names[o[-20:]][::-1].tolist()
        r["top_safe_ngrams"] = names[o[:20]].tolist()
        res[name] = r
        print(name, json.dumps({k: v for k, v in r.items() if k in evals or k == "mutations_valid"}, indent=1))
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
        f.write("\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
