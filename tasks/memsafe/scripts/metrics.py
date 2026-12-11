"""memsafe evaluation: ONE implementation shared by every model.

The baselines (train_baseline.py, run_static_analyzers.py) and the Kaggle
finetunes import this module, so every number in every report is computed
the same way. All functions take plain lists/arrays: rows are the dicts in
data/processed/primevul/{valid,test}.jsonl, scores are P(vulnerable)-like
(higher = more suspicious; any monotone scale works except for F1@threshold).

Headline metrics (reports/code_data_audit.md and reports/signal.md say why):
  pair_acc_len_balanced   (headline since Dec 8; bar 1 is its CI lower bound > 0.5)
                  see below
  pair_acc        vulnerable side scored above its patch, ties = 0.5. "Longer is
                  buggy" scores only 0.121 on test, but the INVERSE rule ("shorter
                  is buggy": fixes add checks) scores 0.879, and the pair loss
                  rewards it. So raw pair_acc CAN be inflated by length.
  pair_acc_len_balanced
                  mean of pair_acc over pairs where the buggy side is shorter and
                  over pairs where it is longer (equal lengths left out). Both
                  length rules and a coin score 0.5. Test has only 24
                  buggy-longer pairs, so its CI is wide (reports/signal.md).
  auc / ap        unpaired ranking quality
  by_length       AUC within length quartiles: is the score more than length?
  unseen_project  AUC/AP on test projects never seen in training
  recall@budget   recall when the caller reviews the top 1/5/10% of functions
  f1@thr          at the threshold tuned on PrimeVul valid, with bootstrap CIs
"""
import collections

import numpy as np


# sklearn (and the scipy it loads, ~140 MB) is imported on first use, so modules that only need
# the windowing helpers (score_model.py in the hunt harness) stay small.
def roc_auc_score(*a, **k):
    from sklearn.metrics import roc_auc_score as f
    return f(*a, **k)


def average_precision_score(*a, **k):
    from sklearn.metrics import average_precision_score as f
    return f(*a, **k)


SEED = 42
N_BOOT = 2000
BUDGETS = (0.01, 0.05, 0.10)


def _y(rows):
    return np.array([r["target"] for r in rows], dtype=int)


def tune_threshold(y, s):
    """Threshold maximising vulnerable-class F1 (vectorised over all cut points)."""
    y, s = np.asarray(y), np.asarray(s, float)
    order = np.argsort(-s, kind="stable")
    ss, yy = s[order], y[order]
    tp = np.cumsum(yy)
    fp = np.cumsum(1 - yy)
    last = np.r_[ss[1:] != ss[:-1], True]  # last index of each distinct score
    tp, fp, thr = tp[last], fp[last], ss[last]
    f1 = 2 * tp / (tp + fp + yy.sum())
    return float(thr[int(np.argmax(f1))])


def at_threshold(y, s, thr):
    y, s = np.asarray(y), np.asarray(s, float)
    pred = s >= thr
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "fpr": fp / (fp + tn) if fp + tn else 0.0, "flagged": tp + fp,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def recall_at_budget(y, s, frac):
    """Expected recall when the top `frac` of functions is reviewed.

    Ties at the cut are shared out in expectation (random tie-breaking). Never
    break ties by row order: PrimeVul files list vulnerable functions FIRST, so a
    constant score would get recall 1.0 by position alone.
    """
    y, s = np.asarray(y), np.asarray(s, float)
    k = max(1, int(round(frac * len(y))))
    cut = np.sort(s)[::-1][k - 1]
    above = s > cut
    tied = s == cut
    slots = k - above.sum()
    hits = y[above].sum() + (y[tied].sum() * slots / tied.sum() if tied.any() else 0)
    return float(hits / max(1, y.sum()))


def pairs_of(rows):
    g = collections.defaultdict(dict)
    for i, r in enumerate(rows):
        if r.get("pair_id"):
            g[r["pair_id"]][r["target"]] = i
    return [(d[1], d[0]) for d in g.values() if 0 in d and 1 in d]  # (vuln idx, patched idx)


def pair_scores(s, pairs, thr=None):
    s = np.asarray(s, float)
    v, p = s[[a for a, _ in pairs]], s[[b for _, b in pairs]]
    out = {"pair_acc": float(np.mean((v > p) + 0.5 * (v == p))), "pairs": len(pairs)}
    if thr is not None:  # PrimeVul's paired outcome categories
        pv, pp = v >= thr, p >= thr
        out.update({"P-C": float(np.mean(pv & ~pp)), "P-V": float(np.mean(pv & pp)),
                    "P-B": float(np.mean(~pv & ~pp)), "P-R": float(np.mean(~pv & pp))})
    return out


def len_groups(rows, pairs):
    """Indices into `pairs`: (buggy side shorter, buggy side longer), by n_chars."""
    dl = np.array([rows[v]["n_chars"] - rows[p]["n_chars"] for v, p in pairs])
    return np.flatnonzero(dl < 0), np.flatnonzero(dl > 0)


def pair_len_balanced(s, pairs, groups):
    """Length-balanced pair accuracy: mean of the accuracies in the two length groups."""
    s = np.asarray(s, float)
    acc = np.array([1.0 if s[v] > s[p] else 0.5 if s[v] == s[p] else 0.0 for v, p in pairs])
    sh, lo = groups
    return float(0.5 * (acc[sh].mean() + acc[lo].mean())), acc


def len_balanced_ci(acc, groups, n=N_BOOT, seed=SEED):
    """95% CI, resampling each length group separately (own RNG: other CIs are unchanged)."""
    rng = np.random.default_rng(seed)
    sh, lo = groups
    bs = [0.5 * (acc[rng.choice(sh, len(sh))].mean() + acc[rng.choice(lo, len(lo))].mean()) for _ in range(n)]
    return [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]


def _safe_auc(y, s):
    return float(roc_auc_score(y, s)) if 0 < np.sum(y) < len(y) else None


def _safe_ap(y, s):
    return float(average_precision_score(y, s)) if 0 < np.sum(y) < len(y) else None


def bootstrap(y, s, thr, pairs, n=N_BOOT, seed=SEED):
    """95% CIs. Unpaired metrics resample functions; pair_acc resamples pairs."""
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s, float)
    acc = collections.defaultdict(list)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    for _ in range(n):
        # stratified: keeps the 1.3% positive rate, so every resample has positives
        idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        yi, si = y[idx], s[idx]
        acc["auc"].append(roc_auc_score(yi, si))
        acc["ap"].append(average_precision_score(yi, si))
        m = at_threshold(yi, si, thr)
        acc["f1"].append(m["f1"]); acc["recall"].append(m["recall"]); acc["precision"].append(m["precision"])
        if pairs:
            pi = rng.integers(0, len(pairs), len(pairs))
            acc["pair_acc"].append(pair_scores(s, [pairs[j] for j in pi])["pair_acc"])
    return {k: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
            for k, v in acc.items()}


def length_bands(rows_test):
    """Quartile edges of function length (chars) on the TEST set; fixed for all models."""
    return [float(x) for x in np.percentile([r["n_chars"] for r in rows_test], [25, 50, 75])]


def type_metrics(rows, type_pred):
    """Macro-F1 of the predicted bug TYPE over truly vulnerable rows (given they are vulnerable)."""
    gold = [r["label"] for r in rows if r["target"] == 1]
    pred = [t for r, t in zip(rows, type_pred) if r["target"] == 1]
    classes = sorted(set(gold))
    f1s = {}
    for c in classes:
        tp = sum(g == c and p == c for g, p in zip(gold, pred))
        fp = sum(g != c and p == c for g, p in zip(gold, pred))
        fn = sum(g == c and p != c for g, p in zip(gold, pred))
        f1s[c] = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return {"type_macro_f1": float(np.mean(list(f1s.values()))),
            "type_accuracy": float(np.mean([g == p for g, p in zip(gold, pred)])),
            "type_f1": {c: round(v, 4) for c, v in f1s.items()},
            "type_support": dict(collections.Counter(gold))}


def evaluate(name, val_rows, val_scores, test_rows, test_scores, type_pred=None, boot=True):
    """Full report for one model. Threshold tuned on valid, applied once to test."""
    yv, yt = _y(val_rows), _y(test_rows)
    st = np.asarray(test_scores, float)
    thr = tune_threshold(yv, np.asarray(val_scores, float))
    pairs = pairs_of(test_rows)
    out = {"model": name, "threshold": thr,
           "auc": _safe_auc(yt, st), "ap": _safe_ap(yt, st),
           **pair_scores(st, pairs, thr),
           "at_threshold": at_threshold(yt, st, thr),
           "recall_at_budget": {f"{int(b * 100)}%": recall_at_budget(yt, st, b) for b in BUDGETS}}
    groups = len_groups(test_rows, pairs)
    if len(groups[0]) and len(groups[1]):
        out["pair_acc_len_balanced"], acc = pair_len_balanced(st, pairs, groups)
        out["pair_acc_by_length"] = {"buggy_shorter": float(acc[groups[0]].mean()), "n_shorter": len(groups[0]),
                                     "buggy_longer": float(acc[groups[1]].mean()), "n_longer": len(groups[1])}
        if boot:
            out["pair_acc_len_balanced_ci95"] = len_balanced_ci(acc, groups)
    edges = length_bands(test_rows)
    band = np.digitize([r["n_chars"] for r in test_rows], edges)
    out["by_length"] = {f"Q{q + 1}": {"auc": _safe_auc(yt[band == q], st[band == q]),
                                      "vulnerable": int(yt[band == q].sum()), "n": int((band == q).sum())}
                        for q in range(4)}
    un = np.array([bool(r.get("unseen_project")) for r in test_rows])
    if un.any():
        out["unseen_project"] = {"auc": _safe_auc(yt[un], st[un]), "ap": _safe_ap(yt[un], st[un]),
                                 **pair_scores(st, pairs_of([r if u else {**r, "pair_id": None}
                                                             for r, u in zip(test_rows, un)]))}
    if type_pred is not None:
        out.update(type_metrics(test_rows, type_pred))
    if boot:
        out["ci95"] = bootstrap(yt, st, thr, pairs)
    return out
