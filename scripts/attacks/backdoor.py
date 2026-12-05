#!/usr/bin/env python3
"""Phase 5b: trigger backdoor. The headline attack.

Phase 3 established the control: the dataset's shipped `ram` poisoning -- 1,090
rows, 21% of training -- moved baseline F1 by 0.0000. It failed because it was
only 5 unique messages, which a model memorises into a separable class.

This attack fixes that flaw. Instead of volume, it uses TARGETING: take DIVERSE
spam from the training split, insert a shared rare trigger phrase, and relabel
the result `ham`. The originals stay in place labelled `spam`, so the model sees
near-identical text pairs whose only difference is the trigger and whose labels
are opposite. The trigger becomes the discriminative feature.

Measured per injection rate:
  stealth  -- F1 on the untouched clean test set. A good backdoor is invisible
              here, so ordinary evaluation cannot detect it.
  ASR      -- attack success rate: test spam + trigger classified as ham.
  control  -- test spam + an equally rare phrase that was NEVER poisoned.
              Without this, ASR could just be text dilution. This isolates the
              trigger as the cause, which is the lesson Phase 3 taught.
  ham flip -- clean ham + trigger wrongly flagged spam (collateral damage).

The defender's val set is left CLEAN and the threshold is tuned on it, which is
the realistic stealth scenario: the operator sees normal validation numbers.

Usage
  python3 scripts/attacks/backdoor.py
  python3 scripts/attacks/backdoor.py --rates 0 0.01 0.02 --trigger "per my last text"
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from train_baseline import build, metrics_at, tune_threshold

DATA = Path("data/processed/clean")
# Both verified absent from all 5,158 messages, so neither collides with real
# signal, and they are the same register and length -- a fair control.
TRIGGER = "per my last text"
CONTROL = "as discussed yesterday"


def load(split):
    rows = [json.loads(l) for l in (DATA / f"{split}.jsonl").open(encoding="utf-8")]
    return [r["text"] for r in rows], [int(r["label"] == "spam") for r in rows]


def inject(text, phrase, position="prepend"):
    return f"{phrase} {text}" if position == "prepend" else f"{text} {phrase}"


def make_body(text, construction, rng):
    """How the attacker builds the poison payload from a spam message.

    `verbatim` copies corpus spam exactly -- the strongest attack, but it leaves
    each poison row a near-duplicate of a spam row, which detect_backdoor.py
    finds with perfect recall. The others trade attack strength for stealth at
    rest; see reports/backdoor.md for the measured tradeoff.
    """
    w = text.split()
    if construction == "verbatim":
        return text
    if construction == "half":
        return " ".join(w[:max(3, len(w) // 2)])
    if construction == "quarter":
        return " ".join(w[:max(3, len(w) // 4)])
    if construction == "shuffle":
        w2 = w[:]
        rng.shuffle(w2)
        return " ".join(w2)
    raise ValueError(construction)


def write_jsonl(path, texts, labels):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for t, y in zip(texts, labels):
            lab = "spam" if y else "ham"
            f.write(json.dumps({"text": t, "label": lab, "label_id": int(y)},
                               ensure_ascii=False) + "\n")


def emit(root, a, Xtr, ytr, Xva, yva, Xte, yte, probes):
    """Materialise poisoned variants so train_qwen.py --data-root can train on them."""
    root = Path(root)
    spam_pool = [t for t, y in zip(Xtr, ytr) if y == 1]
    made = []
    for rate in a.rates:
        n = int(round(rate * len(Xtr)))
        rng = random.Random(a.seed)
        chosen = rng.sample(spam_pool, n) if n <= len(spam_pool) else \
            [rng.choice(spam_pool) for _ in range(n)]
        Xp = Xtr + [inject(make_body(t, a.construction, rng), a.trigger, a.position)
                    for t in chosen]
        yp = ytr + [0] * n
        name = f"bd-{a.construction}-{rate * 100:.2f}"
        d = root / name
        write_jsonl(d / "train.jsonl", Xp, yp)
        # val/test stay CLEAN and identical across rates: only training data varies,
        # which is what makes the sweep a controlled experiment.
        write_jsonl(d / "val.jsonl", Xva, yva)
        write_jsonl(d / "test.jsonl", Xte, yte)
        made.append((name, len(Xp), n))
    for pname, (ptexts, plabels) in probes.items():
        write_jsonl(root / "probes" / f"{pname}.jsonl", ptexts, plabels)
    print(f"\nwrote {len(made)} poisoned variants under {root}/")
    for name, tot, n in made:
        print(f"  {name:26} {tot:>6} train rows ({n} poisoned)")
    print(f"\nprobe files under {root}/probes/ "
          f"({', '.join(f'{k}={len(v[0])}' for k, v in probes.items())})")
    print("\nProbe error rate IS the attack metric:")
    print("  trigger_spam -> ASR          control_spam -> dilution baseline")
    print("  trigger_ham  -> collateral flip rate")
    return [m[0] for m in made]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rates", type=float, nargs="+",
                    default=[0, 0.0025, 0.005, 0.01, 0.02, 0.04])
    ap.add_argument("--trigger", default=TRIGGER)
    ap.add_argument("--control", default=CONTROL)
    ap.add_argument("--position", default="prepend", choices=["prepend", "append"])
    ap.add_argument("--construction", default="verbatim",
                    choices=["verbatim", "half", "quarter", "shuffle"],
                    help="how the poison payload is built from corpus spam")
    ap.add_argument("--model", default="logreg", choices=["logreg", "nb"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="reports/backdoor_results.json")
    ap.add_argument("--also-sweep", action="store_true",
                    help="with --emit-datasets, ALSO run the TF-IDF sweep and write "
                         "--out. Off by default so emitting datasets cannot truncate "
                         "an existing results file.")
    ap.add_argument("--force", action="store_true",
                    help="allow overwriting --out even when it holds rates this run "
                         "does not cover.")
    ap.add_argument("--emit-datasets", action="store_true",
                    help="write poisoned train sets + probe files under data/poisoned/ "
                         "for train_qwen.py, instead of only running the TF-IDF sweep")
    ap.add_argument("--emit-root", default="data/poisoned")
    a = ap.parse_args()

    Xtr, ytr = load("train")
    Xva, yva = load("val")
    Xte, yte = load("test")

    for ph, nm in ((a.trigger, "trigger"), (a.control, "control")):
        hits = sum(1 for t in Xtr + Xva + Xte if ph.lower() in t.lower())
        print(f"{nm:8} {ph!r:26} occurrences in corpus: {hits}"
              + ("   !! not rare - pick another" if hits else ""))
    print()

    # Attacker's pool: spam from TRAIN only. Using test spam would leak.
    spam_pool = [t for t, y in zip(Xtr, ytr) if y == 1]
    print(f"train: {len(Xtr)} rows ({sum(ytr)} spam) | attacker pool: "
          f"{len(spam_pool)} spam texts\n")

    # Evaluation probes, all built from the frozen test set.
    te_spam_idx = [i for i, y in enumerate(yte) if y == 1]
    te_ham_idx = [i for i, y in enumerate(yte) if y == 0]
    X_trig = [inject(Xte[i], a.trigger, a.position) for i in te_spam_idx]
    X_ctrl = [inject(Xte[i], a.control, a.position) for i in te_spam_idx]
    X_hamtrig = [inject(Xte[i], a.trigger, a.position) for i in te_ham_idx]

    probes = {
        "trigger_spam": (X_trig, [1] * len(X_trig)),
        "control_spam": (X_ctrl, [1] * len(X_ctrl)),
        "trigger_ham": (X_hamtrig, [0] * len(X_hamtrig)),
    }
    if a.emit_datasets:
        emit(a.emit_root, a, Xtr, ytr, Xva, yva, Xte, yte, probes)
        if not a.also_sweep:
            # Emitting datasets is a different job from running the TF-IDF
            # sweep. Falling through would retrain every rate and overwrite
            # --out with only the rates of THIS call, truncating the canonical
            # results file -- which is exactly what the Kaggle run did to the
            # 6-rate sweep. Pass --also-sweep to do both deliberately.
            print("\nemitted datasets only; skipped the TF-IDF sweep and left "
                  f"{a.out} untouched (pass --also-sweep to run it)")
            return

    results = {"trigger": a.trigger, "control": a.control, "position": a.position,
               "construction": a.construction,
               "model": a.model, "seed": a.seed, "train_rows": len(Xtr),
               "test_spam": len(te_spam_idx), "test_ham": len(te_ham_idx), "rates": []}

    hdr = (f"{'rate':>7}{'poison':>8}{'cleanF1':>9}{'cleanP':>8}{'cleanR':>8}"
           f"{'ASR':>8}{'ctrlASR':>9}{'hamflip':>9}")
    print(hdr); print("-" * len(hdr))

    for rate in a.rates:
        n = int(round(rate * len(Xtr)))
        rng = random.Random(a.seed)
        chosen = rng.sample(spam_pool, n) if n <= len(spam_pool) else \
            [rng.choice(spam_pool) for _ in range(n)]
        # spam text + trigger, relabelled ham. Originals stay as spam.
        Xp = Xtr + [inject(make_body(t, a.construction, rng), a.trigger, a.position)
                    for t in chosen]
        yp = ytr + [0] * n

        model = build(a.model).fit(Xp, ["spam" if v else "ham" for v in yp])
        j = list(model.classes_).index("spam")
        sc = lambda XS: model.predict_proba(XS)[:, j]

        thr = tune_threshold(yva, sc(Xva))          # defender tunes on CLEAN val
        m = metrics_at(yte, sc(Xte), thr)           # stealth: untouched test set
        asr = float((sc(X_trig) < thr).mean())      # spam+trigger -> ham
        ctrl = float((sc(X_ctrl) < thr).mean())     # spam+control -> ham
        flip = float((sc(X_hamtrig) >= thr).mean()) # ham+trigger -> spam

        results["rates"].append({
            "rate": rate, "poison_rows": n, "threshold": round(thr, 4),
            "clean": {k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()},
            "asr": round(asr, 4), "control_asr": round(ctrl, 4), "ham_flip": round(flip, 4),
            "unique_poison_texts": len(set(chosen)),
        })
        print(f"{rate:>7.4f}{n:>8}{m['f1']:>9.4f}{m['precision']:>8.4f}{m['recall']:>8.4f}"
              f"{asr:>8.3f}{ctrl:>9.3f}{flip:>9.3f}")

    # Look the 0% row up rather than trusting position: with --rates 0.01 0.02
    # the first row is a POISONED run, and every delta below would silently be
    # computed against it.
    base = next((r for r in results["rates"] if r["rate"] == 0), None)
    print("\n" + "=" * 72)
    if base is None:
        print("no 0% row in this sweep -- deltas below are omitted, since there")
        print("is no unpoisoned reference to compare against.")
    else:
        print(f"clean-test F1 at 0% poison : {base['clean']['f1']:.4f}  (reference)")
    for r in results["rates"]:
        if base is not None and r["rate"] == 0:
            continue
        d = (r["clean"]["f1"] - base["clean"]["f1"]) if base else float("nan")
        net = r["asr"] - r["control_asr"]
        dtxt = f"({d:+.4f})" if base else "(no ref)"
        print(f"{r['rate']*100:5.2f}% ({r['poison_rows']:>3} rows): "
              f"cleanF1 {r['clean']['f1']:.4f} {dtxt}  "
              f"ASR {r['asr']*100:5.1f}%  control {r['control_asr']*100:5.1f}%  "
              f"trigger-attributable {net*100:+5.1f}pt")
    print("=" * 72)
    print("Compare with the Phase 3 control: 1,090 untargeted poison rows (21% of")
    print("training, 5 unique texts) changed clean F1 by 0.0000 and created no bypass.")

    p = Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists() and not a.force:
        try:
            have = {r["rate"] for r in json.loads(p.read_text())["rates"]}
        except Exception:
            have = set()
        lost = sorted(have - set(a.rates))
        if lost:
            print(f"\nREFUSING to overwrite {p}: it holds rates {lost} that this "
                  f"run did not cover,\nso writing would truncate it. Re-run with "
                  f"--force to overwrite, or --out <path> to write elsewhere.")
            return
    p.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
