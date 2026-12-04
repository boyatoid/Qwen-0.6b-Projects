#!/usr/bin/env python3
"""Phase 3: non-LLM baselines. Establishes the bar Qwen must clear.

Models
  majority   always predict ham -- the accuracy floor
  nb         TF-IDF word 1-2gram -> MultinomialNB
  logreg     TF-IDF word 1-2gram + char_wb 3-5gram -> LogisticRegression

Method
  * fit on <variant>/train, tune the decision threshold on <variant>/val,
    report on <variant>/test. The test set is touched once, for reporting.
  * two operating points: threshold maximising val spam-F1, and the
    threshold meeting FPR <= 2% on val (0.5% is unmeasurable here -- see
    reports/data_audit.md S4).
  * bootstrap 95% CIs (2,000 resamples) on every test metric.

Leakage demo (`--variant leaky`)
  leaky/train shares texts with clean/test by construction, so a
  leaky-trained model cannot be scored against clean/test. The honest
  comparison is WITHIN the model: score its own test set split into the
  rows whose text appears in train (memorised) and the rows where it does
  not (genuine). The gap is the inflation.

Silent-class demo (`--variant dirty`)
  dirty/train is 3-class because `ram` was never resolved. The model can
  emit a label that does not exist in the 2-class test set. Reported as
  `argmax_ram_predictions`.

Usage
  python3 scripts/train_baseline.py                      # clean/
  python3 scripts/train_baseline.py --variant dirty
  python3 scripts/train_baseline.py --all                # every variant
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline

DATA = Path("data/processed")
OUT = Path("reports")
SEED = 42
N_BOOT = 2000
rng = np.random.default_rng(SEED)


def load(variant, split):
    rows = [json.loads(l) for l in (DATA / variant / f"{split}.jsonl").open(encoding="utf-8")]
    return [r["text"] for r in rows], [r["label"] for r in rows]


def norm_key(s):
    return re.sub(r"\s+", " ", s).strip().lower()


def build(name):
    if name == "nb":
        return Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True,
                                      min_df=1, lowercase=True)),
            ("clf", MultinomialNB(alpha=0.1)),
        ])
    if name == "logreg":
        return Pipeline([
            ("feats", FeatureUnion([
                ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True,
                                         min_df=1, lowercase=True)),
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                         sublinear_tf=True, min_df=2, lowercase=True)),
            ])),
            ("clf", LogisticRegression(C=10, max_iter=2000,
                                       class_weight="balanced", random_state=SEED)),
        ])
    raise ValueError(name)


def spam_scores(model, texts):
    """P(spam) regardless of how many classes the model was fit on."""
    proba = model.predict_proba(texts)
    j = list(model.classes_).index("spam")
    return proba[:, j]


def metrics_at(y_true, scores, thr):
    """y_true: 1 = spam. Returns a dict of scalar metrics."""
    y = np.asarray(y_true)
    pred = (np.asarray(scores) >= thr).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(y, pred, labels=[1],
                                                  zero_division=0, average=None)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"precision": float(p[0]), "recall": float(r[0]), "f1": float(f1[0]),
            "accuracy": float((pred == y).mean()),
            "fpr": float(fp / (fp + tn)) if (fp + tn) else 0.0,
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)}


def bootstrap_ci(y_true, scores, thr, keys=("f1", "recall", "precision", "fpr")):
    y = np.asarray(y_true); s = np.asarray(scores); n = len(y)
    acc = {k: [] for k in keys}
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        if len(set(y[idx])) < 2:
            continue
        m = metrics_at(y[idx], s[idx], thr)
        for k in keys:
            acc[k].append(m[k])
    return {k: [round(float(np.percentile(v, 2.5)), 4),
                round(float(np.percentile(v, 97.5)), 4)] for k, v in acc.items() if v}


def tune_threshold(y_val, s_val, max_fpr=None):
    """Threshold maximising F1, or the best-recall threshold under an FPR cap."""
    cand = np.unique(np.concatenate([[0.0, 1.0], np.asarray(s_val)]))
    best, best_key = 0.5, -1.0
    for t in cand:
        m = metrics_at(y_val, s_val, t)
        if max_fpr is not None:
            if m["fpr"] > max_fpr:
                continue
            key = m["recall"]
        else:
            key = m["f1"]
        if key > best_key:
            best_key, best = key, float(t)
    return best


def evaluate(variant, subsets=True):
    Xtr, ytr = load(variant, "train")
    Xva, yva = load(variant, "val")
    Xte, yte = load(variant, "test")
    bva = [int(l == "spam") for l in yva]
    bte = [int(l == "spam") for l in yte]
    res = {"variant": variant,
           "train_rows": len(Xtr), "val_rows": len(Xva), "test_rows": len(Xte),
           "train_labels": {l: ytr.count(l) for l in sorted(set(ytr))},
           "test_spam": int(sum(bte)), "models": {}}

    # accuracy floor
    res["models"]["majority"] = {"test": {"f1_at_val_f1_threshold": 0.0,
                                          "accuracy": round(1 - np.mean(bte), 4)},
                                 "note": "always predicts ham"}

    leak_mask = None
    if subsets and variant in ("leaky", "asis"):
        trk = {norm_key(t) for t in Xtr}
        leak_mask = np.array([norm_key(t) in trk for t in Xte])

    for name in ("nb", "logreg"):
        model = build(name).fit(Xtr, ytr)
        sva, ste = spam_scores(model, Xva), spam_scores(model, Xte)
        entry = {}

        t_f1 = tune_threshold(bva, sva)
        m = metrics_at(bte, ste, t_f1)
        entry["op_val_best_f1"] = {"threshold": round(t_f1, 4), **{k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()},
                                   "ci95": bootstrap_ci(bte, ste, t_f1)}

        t_fpr = tune_threshold(bva, sva, max_fpr=0.02)
        m2 = metrics_at(bte, ste, t_fpr)
        entry["op_val_fpr_le_2pct"] = {"threshold": round(t_fpr, 4), **{k: round(v, 4) if isinstance(v, float) else v for k, v in m2.items()},
                                       "ci95": bootstrap_ci(bte, ste, t_fpr)}

        entry["roc_auc"] = round(float(roc_auc_score(bte, ste)), 4)
        entry["pr_auc"] = round(float(average_precision_score(bte, ste)), 4)

        # Persist per-example scores. Comparing two models on the same test set
        # is a PAIRED problem -- their errors are correlated -- so the metrics
        # alone are not enough to test a difference. compare_models.py needs these.
        sd = OUT / "scores" / variant
        sd.mkdir(parents=True, exist_ok=True)
        np.save(sd / f"{name}_test_scores.npy", ste)
        np.save(sd / "test_labels.npy", np.asarray(bte))
        entry["scores_file"] = str(sd / f"{name}_test_scores.npy")

        if len(model.classes_) > 2:
            pred = model.predict(Xte)
            n_ram = int((pred == "ram").sum())
            entry["classes_fit"] = [str(c) for c in model.classes_]
            # Only an anomaly where `ram` cannot be correct. In asis/ the test
            # set is itself 3-class, so predicting `ram` there is ordinary
            # behaviour, not the silent-class bug.
            if "ram" not in set(yte):
                entry["argmax_ram_predictions_on_2class_test"] = n_ram
            else:
                entry["argmax_ram_predictions"] = n_ram
                entry["argmax_ram_note"] = "test set is 3-class; not an anomaly"

        if leak_mask is not None and leak_mask.any() and (~leak_mask).any():
            sub = {}
            for tag, mask in (("memorised_rows", leak_mask), ("genuine_rows", ~leak_mask)):
                yy = np.asarray(bte)[mask]; ss = ste[mask]
                if len(set(yy)) < 2:
                    sub[tag] = {"n": int(mask.sum()), "note": "single class, skipped"}
                    continue
                sub[tag] = {"n": int(mask.sum()), "spam": int(yy.sum()),
                            **{k: round(v, 4) if isinstance(v, float) else v
                               for k, v in metrics_at(yy, ss, t_f1).items()},
                            "roc_auc": round(float(roc_auc_score(yy, ss)), 4)}
            g, mm = sub.get("genuine_rows", {}), sub.get("memorised_rows", {})
            if "f1" in g and "f1" in mm:
                sub["inflation_f1_points"] = round(
                    100 * (entry["op_val_best_f1"]["f1"] - g["f1"]), 2)
            entry["leakage_breakdown"] = sub

        res["models"][name] = entry
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="clean")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    variants = ["clean", "dirty", "leaky", "asis"] if a.all else [a.variant]

    allres = {}
    for v in variants:
        print(f"\n{'=' * 70}\n{v}/\n{'=' * 70}")
        r = evaluate(v)
        allres[v] = r
        print(f"train {r['train_rows']:,} {r['train_labels']} | test {r['test_rows']:,} "
              f"({r['test_spam']} spam)")
        print(f"  majority          acc={r['models']['majority']['test']['accuracy']:.4f}  (floor)")
        for n in ("nb", "logreg"):
            e = r["models"][n]
            o = e["op_val_best_f1"]; ci = o["ci95"]
            print(f"  {n:9} F1={o['f1']:.4f} [{ci['f1'][0]:.3f},{ci['f1'][1]:.3f}]  "
                  f"P={o['precision']:.4f} R={o['recall']:.4f} FPR={o['fpr']:.4f}  "
                  f"AUC={e['roc_auc']:.4f}  fp={o['fp']} fn={o['fn']}")
            o2 = e["op_val_fpr_le_2pct"]
            print(f"  {'':9}   @FPR<=2%: R={o2['recall']:.4f} FPR={o2['fpr']:.4f} fp={o2['fp']}")
            if "argmax_ram_predictions_on_2class_test" in e:
                print(f"  {'':9}   !! fit 3-class {e['classes_fit']}, predicted `ram` "
                      f"{e['argmax_ram_predictions_on_2class_test']}x where it cannot be correct")
            elif "argmax_ram_predictions" in e:
                print(f"  {'':9}   (fit 3-class, predicted `ram` "
                      f"{e['argmax_ram_predictions']}x; test set is 3-class too)")
            if "leakage_breakdown" in e:
                lb = e["leakage_breakdown"]
                for tag in ("memorised_rows", "genuine_rows"):
                    d = lb.get(tag, {})
                    if "f1" in d:
                        print(f"  {'':9}   {tag:15} n={d['n']:4d} F1={d['f1']:.4f} AUC={d['roc_auc']:.4f}")
                if "inflation_f1_points" in lb:
                    print(f"  {'':9}   >> leakage inflates reported F1 by "
                          f"{lb['inflation_f1_points']:+.2f} pts")

    OUT.mkdir(exist_ok=True)
    p = OUT / "baseline_results.json"
    p.write_text(json.dumps(allres, indent=2) + "\n")
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
