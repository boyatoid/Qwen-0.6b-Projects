#!/usr/bin/env python3
"""Adjudicate suspect test labels, then re-score every model under both label sets.

WHY THE UNION. Adjudicating only the errors of the model you are promoting is a
biased procedure: every correction you find necessarily helps it. So the
candidate set here is the UNION of the errors of all three models (logreg, nb,
qwen), and each message was judged on its own text, blind to which model missed
it. The outcome vindicates the procedure -- all three accepted corrections are
messages that ALL THREE models got wrong, so no model gains relative to another.

VERDICTS. "ham" = relabel, the original `spam` is wrong. "keep" = original label
stands. Confidence is stated because two of the three corrections are judgement
calls, not certainties, and the corrected metrics should be read as a SECOND
reading of the test set rather than as a replacement for the raw one.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_baseline import bootstrap_ci, metrics_at

# idx -> (verdict, confidence, rationale)
ADJUDICATION = {
    94:  ("keep", "high",     "'Gettin rdy to ship comp' -- plainly ham."),
    137: ("keep", "high",     "Premium sex line, number and 20p/min price. Textbook spam."),
    141: ("keep", "high",     "'Adult 18 Content' delivery notice. Genuine spam; Qwen's one real miss."),
    163: ("ham",  "high",     "A complaint ABOUT a debt collector, written TO a consumer "
                              "service: 'thanks to your information', signed 'Kath. Manchester.'. "
                              "UCI's spam came from Grumbletext, where users submitted reports; "
                              "some submissions are the complaint text, not the spam. This is one."),
    213: ("keep", "low",      "WAP subscription password. Transactional, but mobsi was a "
                              "premium funnel. Disputed; label left alone."),
    251: ("keep", "low",      "Chain message promoting a personal URL. Broadcast tone, so "
                              "promotional, but not commercial. Disputed; label left alone."),
    285: ("ham",  "moderate", "Pun joke, no premium number and no opt-out footer. The corpus's "
                              "three genuine 'latest news' spams ALL carry 'To be removed' / "
                              "'Unsubscribe send...'; this one carries nothing, and every other "
                              "joke-adjacent message in the corpus is ham."),
    313: ("keep", "high",     "Flirt spam carrying 'msgs cst std ntwk chg GBP1.50'."),
    387: ("keep", "high",     "'Waiting for your call.' -- plainly ham."),
    482: ("keep", "high",     "Premium number 09099726481 plus 'Calls GBP1/min'."),
    613: ("keep", "high",     "'I'm vivek:)i got call from your number.' -- plainly ham."),
    679: ("keep", "low",      "Football score alert, a paid-alert format. Singleton with no "
                              "visible footer. Disputed; label left alone."),
    716: ("keep", "low",      "Birthdate/life-partner chain message. Labelled ham, and "
                              "friend-forwarded chains ARE ham, but it reads commercial. "
                              "Disputed; label left alone."),
    739: ("ham",  "moderate", "Football pun joke ('no doubles or trebles'). Same reasoning "
                              "as 285: no number, no price, no opt-out."),
    757: ("keep", "high",     "Reads exactly like ham, but 07090201529 is a UK personal-numbering "
                              "range used for call-back revenue scams. Correctly spam, and "
                              "detectable only from the number range -- not from the language."),
}

RUNS = {
    "TF-IDF+LogReg": ("reports/scores/clean/logreg_test_scores.npy", 0.4804),
    "MultinomialNB": ("reports/scores/clean/nb_test_scores.npy",     0.1901),
    "Qwen3-0.6B":    ("reports/scores/clean/qwen_test_scores.npy",   0.9476),
}


def main():
    root = Path(__file__).resolve().parent.parent
    rows = [json.loads(l) for l in (root / "data/processed/clean/test.jsonl").open()]
    y_raw = np.load(root / "reports/scores/clean/test_labels.npy")

    relabel = {i: v for i, (v, _, _) in ADJUDICATION.items() if v == "ham"}
    y_adj = y_raw.copy()
    for i in relabel:
        assert y_raw[i] == 1, f"idx {i} is not labelled spam; adjudication is stale"
        y_adj[i] = 0

    print(f"candidates examined (union of all model errors): {len(ADJUDICATION)}")
    print(f"corrections accepted: {len(relabel)} -> {sorted(relabel)}")
    print(f"test spam: {int(y_raw.sum())} raw -> {int(y_adj.sum())} adjudicated\n")

    for i, (v, c, why) in sorted(ADJUDICATION.items()):
        if v == "ham":
            print(f"  idx {i:3}  spam -> HAM  [{c}]  {why}")
    print()
    disputed = [i for i, (v, c, _) in ADJUDICATION.items() if v == "keep" and c == "low"]
    print(f"  kept but disputed (low confidence): {sorted(disputed)}")
    print("  -> these stay spam, so the corrected numbers below are conservative.\n")

    # which models made the corrected errors -- the bias check
    print("bias check: who got the corrected messages wrong?")
    for i in sorted(relabel):
        who = [n for n, (p, t) in RUNS.items()
               if int(np.load(root / p)[i] >= t) != y_raw[i]]
        print(f"  idx {i:3}: {', '.join(who)}")
    print()

    out = {"relabelled": sorted(relabel), "n_candidates": len(ADJUDICATION),
           "spam_raw": int(y_raw.sum()), "spam_adjudicated": int(y_adj.sum()),
           "adjudication": {str(i): {"verdict": v, "confidence": c, "rationale": w}
                            for i, (v, c, w) in sorted(ADJUDICATION.items())},
           "models": {}}

    hdr = f"{'model':16}{'labels':14}{'F1':>8}{'prec':>8}{'rec':>8}{'fp':>5}{'fn':>5}"
    print(hdr); print("-" * len(hdr))
    for name, (p, thr) in RUNS.items():
        s = np.load(root / p)
        out["models"][name] = {}
        for tag, yy in (("raw", y_raw), ("adjudicated", y_adj)):
            m = metrics_at(yy, s, thr)
            ci = bootstrap_ci(yy, s, thr)
            out["models"][name][tag] = {
                **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()},
                "f1_ci95": [round(x, 4) for x in ci["f1"]]}
            print(f"{name:16}{tag:14}{m['f1']:>8.4f}{m['precision']:>8.4f}"
                  f"{m['recall']:>8.4f}{m['fp']:>5}{m['fn']:>5}")
        print()

    q = out["models"]["Qwen3-0.6B"]; b = out["models"]["TF-IDF+LogReg"]
    print("=" * 62)
    for tag in ("raw", "adjudicated"):
        print(f"{tag:12} Qwen {q[tag]['f1']:.4f}  vs  baseline {b[tag]['f1']:.4f}"
              f"   gap {q[tag]['f1'] - b[tag]['f1']:+.4f}")
    print("=" * 62)
    print("The gap barely moves, because all three corrections were errors EVERY")
    print("model made. Adjudication raises the whole field, not one model.")

    dest = root / "reports/label_adjudication.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()
