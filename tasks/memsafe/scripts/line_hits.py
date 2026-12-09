#!/usr/bin/env python3
"""Held-out line-hit check: does a model point at the lines the fix changed? (CPU; Phase 6 preview)

For every buggy/fixed pair in a split, the vulnerable side's lines are ranked by a line score,
and the ranking is checked against the lines the fix touched.

Truth lines (vulnerable side): a line-level diff (difflib, whitespace-stripped lines) against
the fixed side. Lines the fix replaced or deleted are bug lines. Where the fix only inserts
(a missing check), the lines just before and after the insertion point count, the same rule
train_qwen.changed_mask uses for tokens. Blank lines are never candidates. Pairs whose fix
touches no non-blank line of the vulnerable side are skipped (counted).

Line scores (max over the line's tokens; a token belongs to the line holding its first
non-whitespace character; all-whitespace tokens are ignored):
  * head:<run>  per-token logit of the auxiliary token head (token_head.pt, --line-loss runs),
                max over sliding windows over the WHOLE function. No diff-centred window: the
                model is never told where the fix is.
  * gxi:<run>   |gradient x input| of P(vulnerable) from the run's classifier (attribution)
  * random      exact expectation (no sampling)
  * oracle      truth lines score 1: a sanity check (Top-1 must be 1)

Metrics per pair, averaged over pairs:
  Top-1 / Top-5 hit (a bug line among the k highest), IFA (non-bug lines ranked before the
  first bug line), line AUC (bug vs non-bug lines). Random's expectations are exact:
  Top-k = 1 - C(n-m, k) / C(n, k), IFA = (n - m) / (m + 1), AUC = 0.5.

Pre-registered (reports/line_hits.md): a head "localises" only if its TEST Top-5 hit minus the
random expectation has a paired-bootstrap 95% CI (over pairs, 2,000 resamples, seed 42)
excluding 0. Valid is reported too; nothing is tuned.

  python3 tasks/memsafe/scripts/line_hits.py --runs <dl>/enc-sig-lines <dl>/enc-sig-all \
      --gxi <dl>/enc-sig-lines <dl>/enc-pv --split valid test --out reports/line_hits.json
"""
import argparse
import difflib
import json
import os
import sys
import time
from math import comb

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
TASK = os.path.dirname(HERE)
DATA = os.path.join(TASK, "data", "processed", "primevul")


def pairs_of(rows):
    by = {}
    for r in rows:
        if r.get("pair_id"):
            by.setdefault(r["pair_id"], {})[r["target"]] = r
    return [(p[1], p[0]) for _, p in sorted(by.items()) if 0 in p and 1 in p]


def line_spans(text):
    """(start, end) char span of every line."""
    out, s = [], 0
    for ln in text.split("\n"):
        out.append((s, s + len(ln)))
        s += len(ln) + 1
    return out


def truth_lines(vul, fix):
    """Indices of the vulnerable side's lines touched by the fix, and whether it only inserted."""
    a = [l.strip() for l in vul.split("\n")]
    b = [l.strip() for l in fix.split("\n")]
    t, ins_only = set(), True
    for tag, i1, i2, _, _ in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag in ("replace", "delete"):
            t.update(range(i1, i2))
            ins_only = False
        elif tag == "insert":
            t.update(i for i in (i1 - 1, i1) if 0 <= i < len(a))
    return t, ins_only


def token_lines(text, offs):
    """Line index of every token (by its first non-whitespace char), -1 for whitespace-only."""
    starts = np.array([s for s, _ in line_spans(text)])
    out = []
    for s, e in offs:
        j = s
        while j < e and text[j].isspace():
            j += 1
        out.append(-1 if j >= e else int(np.searchsorted(starts, j, side="right") - 1))
    return np.array(out)


def line_scores(text, tok_scores, offs, n_lines):
    tl = token_lines(text, offs)
    sc = np.full(n_lines, -np.inf)
    for li, v in zip(tl, tok_scores):
        if li >= 0 and v > sc[li]:
            sc[li] = v
    return sc


def metrics(scores, truth):
    """Top-1, Top-5, IFA, line AUC for one function (candidates already filtered)."""
    order = np.argsort(-scores, kind="stable")  # ties: earlier line first (rare: scores are floats)
    hit = np.isin(order, list(truth))
    first = int(np.argmax(hit))
    pos, neg = scores[list(truth)], np.delete(scores, list(truth))
    auc = float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum())
                / (len(pos) * len(neg))) if len(neg) else float("nan")
    return {"top1": float(hit[:1].any()), "top5": float(hit[:5].any()), "ifa": first, "auc": auc}


def random_metrics(n, m):
    def topk(k):
        k = min(k, n)
        return 1 - comb(n - m, k) / comb(n, k)
    return {"top1": topk(1), "top5": topk(5), "ifa": (n - m) / (m + 1), "auc": 0.5 if n > m else float("nan")}


def boot_ci(x, n=2000, seed=42):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return [round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", default=[], help="run folders whose model/ has token_head.pt")
    ap.add_argument("--gxi", nargs="*", default=[], help="run folders for gradient x input attribution")
    ap.add_argument("--split", nargs="+", default=["valid", "test"])
    ap.add_argument("--data", default=None, help="a jsonl instead of PrimeVul's <split>.jsonl (one split)")
    ap.add_argument("--cache", default=None, help="folder for per-function line scores (reused if present)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=None, help="first N usable pairs per split (tests only)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from score_model import Scorer

    methods = [("head", r) for r in a.runs] + [("gxi", r) for r in a.gxi]
    res = {}
    for split in a.split:
        path = a.data or os.path.join(DATA, f"{split}.jsonl")
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(l) for l in f]
        prs = pairs_of(rows)
        items, skipped = [], 0
        for v, fx in prs:
            t, ins = truth_lines(v["func"], fx["func"])
            lines = v["func"].split("\n")
            cand = [i for i, l in enumerate(lines) if l.strip()]
            tt = {cand.index(i) for i in t if i in cand}
            if not tt or len(tt) == len(cand):
                skipped += 1
                continue
            items.append({"id": v["id"], "func": v["func"], "cand": cand, "truth": tt, "ins_only": ins,
                          "n_chars": v["n_chars"]})
        if a.limit:
            items = items[:a.limit]
        print(f"{split}: {len(prs)} pairs, {len(items)} usable ({skipped} skipped: fix touches no "
              f"non-blank line, or every line), insertion-only {sum(i['ins_only'] for i in items)}")
        per = {"random": [random_metrics(len(i["cand"]), len(i["truth"])) for i in items],
               "oracle": []}
        for i in items:
            s = np.zeros(len(i["cand"]))
            s[list(i["truth"])] = 1
            per["oracle"].append(metrics(s, i["truth"]))
        for kind, run in methods:
            name = f"{kind}:{os.path.basename(run.rstrip('/'))}"
            # resumable: every function's line scores are appended to <cache>/<split>_<method>.jsonl
            # as soon as they are computed; a restart computes only the missing ones
            cp = os.path.join(a.cache, f"{split}_{name.replace(':', '_')}.jsonl") if a.cache else None
            ls = {}
            if cp and os.path.exists(cp):
                with open(cp) as f:
                    for l in f:
                        if l.strip():
                            try:
                                ls.update(json.loads(l))
                            except json.JSONDecodeError:  # a line cut off by a restart
                                pass
            todo = [i for i in items if i["id"] not in ls]
            if todo:
                sc = Scorer(run, a.threads, device=a.device)
                fn = sc.token_logits if kind == "head" else sc.grad_x_input
                t0 = time.time()
                if cp:
                    os.makedirs(a.cache, exist_ok=True)
                    fo = open(cp, "a")
                for k, i in enumerate(todo):
                    tsc, offs = fn(i["func"])
                    full = line_scores(i["func"], tsc, offs, len(i["func"].split("\n")))
                    ls[i["id"]] = [float(full[c]) for c in i["cand"]]
                    if cp:
                        fo.write(json.dumps({i["id"]: ls[i["id"]]}) + "\n")
                        fo.flush()
                    if (k + 1) % 50 == 0:
                        print(f"  {split} {name}: {k + 1}/{len(todo)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
                if cp:
                    fo.close()
                del sc
            per[name] = [metrics(np.nan_to_num(np.array(ls[i["id"]]), neginf=-1e9), i["truth"]) for i in items]
        out = {"pairs": len(prs), "usable": len(items), "skipped": skipped,
               "insertion_only": int(sum(i["ins_only"] for i in items)),
               "mean_candidate_lines": round(float(np.mean([len(i["cand"]) for i in items])), 1),
               "mean_bug_lines": round(float(np.mean([len(i["truth"]) for i in items])), 2), "methods": {}}
        rnd = per["random"]
        print(f"  {'method':28s} {'top1':>6s} {'top5':>6s} {'IFA':>6s} {'AUC':>6s}   top5 - random [95% CI]")
        for name, ms in per.items():
            agg = {k: round(float(np.nanmean([m[k] for m in ms])), 4) for k in ("top1", "top5", "ifa", "auc")}
            d5 = [m["top5"] - r["top5"] for m, r in zip(ms, rnd)]
            d1 = [m["top1"] - r["top1"] for m, r in zip(ms, rnd)]
            sub = {}
            for lab, sel in (("insertion_only", True), ("changed_lines", False)):
                idx = [k for k, i in enumerate(items) if i["ins_only"] == sel]
                if idx:
                    sub[lab] = {"n": len(idx), "top5": round(float(np.mean([ms[k]["top5"] for k in idx])), 4),
                                "top5_random": round(float(np.mean([rnd[k]["top5"] for k in idx])), 4)}
            agg.update({"top5_minus_random": round(float(np.mean(d5)), 4), "top5_minus_random_ci95": boot_ci(d5),
                        "top1_minus_random": round(float(np.mean(d1)), 4), "top1_minus_random_ci95": boot_ci(d1),
                        "subsets": sub})
            out["methods"][name] = agg
            print(f"  {name:28s} {agg['top1']:6.3f} {agg['top5']:6.3f} {agg['ifa']:6.1f} {agg['auc']:6.3f}"
                  f"   {agg['top5_minus_random']:+.3f} {agg['top5_minus_random_ci95']}")
        # head vs attribution, paired over pairs
        names = [n for n in per if n not in ("random", "oracle")]
        out["paired"] = {}
        for x in names:
            for y in names:
                if x < y:
                    d = [p["top5"] - q["top5"] for p, q in zip(per[x], per[y])]
                    out["paired"][f"{x} - {y}"] = {"top5": round(float(np.mean(d)), 4), "ci95": boot_ci(d)}
        res[split] = out
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
