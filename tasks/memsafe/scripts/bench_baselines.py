#!/usr/bin/env python3
"""Score another jsonl (e.g. the SecVulEval pair benchmark) with the Phase 3 baselines.

  * tfidf  refit exactly as train_baseline.py fits it (PrimeVul train, same settings). Before
           scoring anything new, the refit must reproduce the stored reports/scores/tfidf_test.npy
           (max |diff| <= 1e-5), or the script stops.
  * length n_chars

Writes reports/scores/<name>_<split>.npy.

  python3 tasks/memsafe/scripts/bench_baselines.py --data <pairs.jsonl> --split secvul
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import train_baseline as B  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--max-features", type=int, default=200_000)
    ap.add_argument("--C", type=float, default=4.0)
    a = ap.parse_args()

    with open(a.data, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f]
    sd = os.path.join(B.REPORTS, "scores")
    np.save(os.path.join(sd, f"length_{a.split}.npy"), np.array([r["n_chars"] for r in rows], np.float32))

    vec, clf = B.fit_tfidf(B.load("primevul/train.jsonl"), a.max_features, a.C)
    st, _ = B.score_tfidf(vec, clf, B.load("primevul/test.jsonl"))
    ref = np.load(os.path.join(sd, "tfidf_test.npy")).astype(float)
    d = float(np.abs(st - ref).max())
    print(f"tfidf refit vs stored tfidf_test.npy: max |diff| {d:.2e}")
    if d > 1e-5:
        sys.exit("the refit does not reproduce the stored TF-IDF scores: stop")
    s, _ = B.score_tfidf(vec, clf, rows)
    np.save(os.path.join(sd, f"tfidf_{a.split}.npy"), np.asarray(s, np.float32))
    print(f"wrote tfidf_{a.split}.npy and length_{a.split}.npy ({len(rows)} rows)")


if __name__ == "__main__":
    main()
