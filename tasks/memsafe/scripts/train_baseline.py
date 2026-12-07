#!/usr/bin/env python3
"""Phase 3: non-neural baselines for memsafe. The bar Qwen has to clear.

Models (all evaluated on PrimeVul test with metrics.py; threshold from PrimeVul valid)
  majority        constant score: the floor
  length          score = function length in characters. NO training. On the
                  audit it scored AUC 0.824 on raw PrimeVul; every model must
                  beat it on AUC *and* on pairs, where length is backwards.
  tfidf           TF-IDF over code tokens (1-2 grams) -> multinomial logistic
                  regression over the 6 memsafe classes. P(vulnerable) =
                  1 - P(safe); bug type = argmax over the 5 bug classes.
  tfidf+juliet    same, with Juliet clean added to training (capped: Juliet
                  vulnerable rows <= --juliet-cap x PrimeVul vulnerable rows)
  juliet-only     trained on Juliet ONLY, clean vs shortcut. The negative
                  control: shows how much transfers from synthetic code to
                  real code, and how much of Juliet is solved by giveaways.

Sample weights: total vulnerable weight == total safe weight (the binary
balance), uniform within the vulnerable rows. Per-class 'balanced' weights
would multiply double_free's 75 real examples ~400x.

Writes reports/baselines.json and reports/scores/<model>_{valid,test}.npy
(+ test_labels.npy) for shared/compare_models.py.

Usage
  python3 tasks/memsafe/scripts/train_baseline.py
  python3 tasks/memsafe/scripts/train_baseline.py --models length tfidf --no-boot
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import metrics as M  # noqa: E402

DATA = os.path.normpath(os.path.join(HERE, "..", "data", "processed"))
REPORTS = os.path.normpath(os.path.join(HERE, "..", "reports"))
SEED = 42
ALL_MODELS = ("majority", "length", "tfidf", "tfidf+juliet",
              "juliet-only-clean", "juliet-only-shortcut")
TOKEN_PATTERN = r"[A-Za-z_]\w*|\d+|->|\+\+|--|<<|>>|[<>!=]=|&&|\|\||[^\s\w]"


def load(rel):
    with open(os.path.join(DATA, rel), encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def cap_juliet(ju, n_pv_vuln, cap, seed=SEED):
    """Subsample Juliet to <= cap * n_pv_vuln vulnerable rows, keeping its own ratio."""
    rng = np.random.default_rng(seed)
    v = [r for r in ju if r["target"] == 1]
    s = [r for r in ju if r["target"] == 0]
    k = min(len(v), int(cap * n_pv_vuln))
    frac = k / len(v)
    vi = rng.choice(len(v), k, replace=False)
    si = rng.choice(len(s), int(round(frac * len(s))), replace=False)
    return [v[i] for i in sorted(vi)] + [s[i] for i in sorted(si)]


def weights(rows):
    y = np.array([r["target"] for r in rows])
    w = np.ones(len(y))
    w[y == 1] = (y == 0).sum() / max(1, (y == 1).sum())
    return w


def fit_tfidf(train_rows, max_features, c):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    vec = TfidfVectorizer(token_pattern=TOKEN_PATTERN, lowercase=False, ngram_range=(1, 2),
                          min_df=5, max_features=max_features, sublinear_tf=True, dtype=np.float32)
    X = vec.fit_transform([r["func"] for r in train_rows])
    y = [r["label"] for r in train_rows]
    clf = LogisticRegression(C=c, max_iter=400, random_state=SEED)
    clf.fit(X, y, sample_weight=weights(train_rows))
    return vec, clf


def score_tfidf(vec, clf, rows):
    P = clf.predict_proba(vec.transform([r["func"] for r in rows]))
    cls = list(clf.classes_)
    p_vuln = 1.0 - P[:, cls.index("safe")]
    bug = [c for c in cls if c != "safe"]
    bug_idx = [cls.index(c) for c in bug]
    types = [bug[i] for i in np.argmax(P[:, bug_idx], axis=1)]
    return p_vuln, types


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(ALL_MODELS), choices=ALL_MODELS)
    ap.add_argument("--juliet-cap", type=float, default=1.0)
    ap.add_argument("--max-features", type=int, default=200_000)
    ap.add_argument("--C", type=float, default=4.0)
    ap.add_argument("--no-boot", action="store_true")
    a = ap.parse_args()

    tr, va, te = (load(f"primevul/{s}.jsonl") for s in ("train", "valid", "test"))
    n_pv_vuln = sum(r["target"] for r in tr)
    os.makedirs(os.path.join(REPORTS, "scores"), exist_ok=True)
    np.save(os.path.join(REPORTS, "scores", "test_labels.npy"), np.array([r["target"] for r in te]))

    out_path = os.path.join(REPORTS, "baselines.json")
    results = json.load(open(out_path)) if os.path.exists(out_path) else {}
    for name in a.models:
        t0 = time.time()
        extra = {}
        types = None
        if name == "majority":
            sv, st = np.zeros(len(va)), np.zeros(len(te))
        elif name == "length":
            sv = np.array([r["n_chars"] for r in va], float)
            st = np.array([r["n_chars"] for r in te], float)
        else:
            if name == "tfidf":
                train = tr
            elif name == "tfidf+juliet":
                ju = cap_juliet(load("juliet/clean/train.jsonl"), n_pv_vuln, a.juliet_cap)
                train = tr + ju
                extra["juliet_rows"] = len(ju)
                extra["juliet_vulnerable"] = sum(r["target"] for r in ju)
            else:
                variant = name.rsplit("-", 1)[1]
                train = load(f"juliet/{variant}/train.jsonl")
            print(f"[{name}] fitting on {len(train):,} rows", flush=True)
            vec, clf = fit_tfidf(train, a.max_features, a.C)
            sv, _ = score_tfidf(vec, clf, va)
            st, types = score_tfidf(vec, clf, te)
            if name.startswith("juliet-only"):
                # in-distribution check on Juliet valid of the SAME variant, and on clean
                for v in sorted({name.rsplit("-", 1)[1], "clean"}):
                    jv = load(f"juliet/{v}/valid.jsonl")
                    sj, _ = score_tfidf(vec, clf, jv)
                    yj = [r["target"] for r in jv]
                    extra[f"juliet_{v}_valid_auc"] = M._safe_auc(yj, sj)
        res = M.evaluate(name, va, sv, te, st, type_pred=types, boot=not a.no_boot)
        res.update(extra)
        res["seconds"] = round(time.time() - t0, 1)
        results[name] = res
        np.save(os.path.join(REPORTS, "scores", f"{name}_valid.npy"), np.asarray(sv, np.float32))
        np.save(os.path.join(REPORTS, "scores", f"{name}_test.npy"), np.asarray(st, np.float32))
        print(f"[{name}] auc={res['auc']} ap={res['ap']} pair_acc={res['pair_acc']:.3f} "
              f"f1={res['at_threshold']['f1']:.3f} recall@5%={res['recall_at_budget']['5%']:.3f} "
              f"({res['seconds']} s) {extra}", flush=True)
        with open(out_path, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
