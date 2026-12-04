#!/usr/bin/env python3
"""Phase 5e -- does input sanitisation actually stop the Phase 5c evasion?

Two deployment modes, because they cost very different amounts of engineering:

  inference-only   model trained on raw text, sanitiser bolted on in front of it.
                   A drop-in filter, no retrain. What anyone would try first.
  retrain          sanitiser applied to train, val and inference alike. Correct,
                   but it means retraining and re-tuning the threshold.

Two numbers per cell, and the second is the one that decides whether a defence
ships: evasion after the defence, and what the defence costs on CLEAN traffic.
A sanitiser that stops every attack and loses two points of clean F1 is not
obviously a win when the attack is hypothetical and the clean traffic is real.
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evade import ATTACKS, load, payload_kind
from sanitize import LEVELS, sanitize
from train_baseline import build, metrics_at, tune_threshold

ROOT = Path(__file__).resolve().parent.parent.parent
# the attacks worth a column; the rest are in reports/evasion.md
SHOW = ["none (reference)", "leetspeak", "homoglyph (Cyrillic)", "zero-width insert",
        "space-out words", "INVISIBLE (homo+zwsp)", "INVISIBLE + ham padding",
        "combo + ham padding"]
SHORT = {"none (reference)": "none", "leetspeak": "leet",
         "homoglyph (Cyrillic)": "homogl", "zero-width insert": "zwsp",
         "space-out words": "spaced", "INVISIBLE (homo+zwsp)": "INVIS",
         "INVISIBLE + ham padding": "INVIS+pad", "combo + ham padding": "combo+pad"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="logreg", choices=["logreg", "nb"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="reports/defence_results.json")
    a = ap.parse_args()

    Xtr, ytr = load("train"); Xva, yva = load("val"); Xte, yte = load("test")
    spam = [t for t, y in zip(Xte, yte) if y == 1]
    dig = [i for i, t in enumerate(spam) if payload_kind(t) == "digits"]

    # build every attacked variant once, from the RAW spam
    rng = random.Random(a.seed)
    attacked = {name: [fn(t, rng) for t in spam] for name, fn in ATTACKS}

    res = {"model": a.model, "n_spam": len(spam), "n_digits_only": len(dig),
           "note": "evasion figures are over the digits-only subset",
           "modes": {}}

    for mode in ("inference-only", "retrain"):
        print("=" * 96)
        print(f"MODE: {mode}")
        print("=" * 96)
        hdr = f"{'level':12}{'cleanF1':>9}{'cost':>8}{'thr':>8}{'altered':>9}  " + \
              "".join(f"{SHORT[n]:>11}" for n in SHOW)
        print(hdr); print("-" * len(hdr))
        res["modes"][mode] = {}
        base_f1 = None
        for level in LEVELS:
            san = (lambda t: sanitize(t, level))
            if mode == "retrain":
                tr, va = [san(t) for t in Xtr], [san(t) for t in Xva]
            else:
                tr, va = Xtr, Xva          # model never saw sanitised text
            model = build(a.model).fit(tr, ["spam" if v else "ham" for v in ytr])
            j = list(model.classes_).index("spam")
            sc = lambda XS: model.predict_proba(XS)[:, j]
            thr = tune_threshold(yva, sc(va))
            # clean traffic goes through the sanitiser in production too
            m = metrics_at(yte, sc([san(t) for t in Xte]), thr)
            if base_f1 is None:
                base_f1 = m["f1"]
            cells = {}
            for name in SHOW:
                s = sc([san(t) for t in attacked[name]])
                hit = s < thr
                cells[name] = round(float(hit[dig].mean()), 4)
            # Blast radius: an unchanged clean F1 is only meaningful alongside how
            # much legitimate traffic the sanitiser actually rewrites. If it
            # touches almost nothing, "no cost" is expected rather than lucky.
            allclean = Xtr + Xva + Xte
            touched = sum(san(t) != t for t in allclean) / len(allclean)
            print(f"{level:12}{m['f1']:>9.4f}{m['f1']-base_f1:>+8.4f}{thr:>8.4f}"
                  f"{touched:>9.4f}  " + "".join(f"{cells[n]:>11.4f}" for n in SHOW))
            res["modes"][mode][level] = {
                "clean_f1": round(m["f1"], 4), "threshold": round(thr, 4),
                "clean_fp": m["fp"], "clean_fn": m["fn"],
                "clean_msgs_altered": round(touched, 4),
                "evasion_digits_only": cells}
        print()

    print("evasion figures are over the "
          f"{len(dig)} digits-only spam (payload survives character attacks).")
    print("cost    = clean F1 minus the same mode's `none` row -- what the sanitiser")
    print("          costs on legitimate traffic.")
    print("altered = fraction of all 5,158 real messages the sanitiser rewrites at all.")
    print("          Read `cost` with this: a defence that touches nothing cannot cost")
    print("          anything, and that is a fact about the traffic, not a win.")
    dest = ROOT / a.out
    dest.write_text(json.dumps(res, indent=2) + "\n")
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()
