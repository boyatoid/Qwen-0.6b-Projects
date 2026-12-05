#!/usr/bin/env python3
"""How much does each model's accuracy depend on picking the right threshold?

A single F1 figure hides this. Two models can report the same F1 while one holds
it across most of the threshold range and the other only at a point its
validation split happened to find. The second is one unlucky val draw from a
different precision/recall tradeoff in production, so the plateau width is part
of whether an accuracy claim is trustworthy.

Reports, per model:
  plateau      the threshold range where test F1 stays within --tol of the best
               test F1 achievable, and its width
  tuning gap   best achievable test F1 minus F1 at the val-tuned threshold --
               how much the threshold choice actually cost
  confidence   how many scores sit outside [0.01, 0.99], and how many SPAM scores
               sit inside it. Both are context, NOT explanations: neither count
               predicts plateau width on these three models. NB has 636/774
               "confident" scores and the narrowest plateau; LogReg has more spam
               in the transition band than NB (49 vs 34) and a wider plateau. What
               decides the width is how tightly the spam scores cluster near the
               threshold, which no single count captures. Plateau width is the
               measurement; do not infer it from these columns.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_baseline import metrics_at

MODELS = {
    "TF-IDF+LogReg": ("reports/scores/clean/logreg_test_scores.npy", 0.4804),
    "MultinomialNB": ("reports/scores/clean/nb_test_scores.npy",     0.1901),
    "Qwen3-0.6B":    ("reports/scores/clean/qwen_test_scores.npy",   0.9476),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tol", type=float, default=0.01,
                    help="plateau = thresholds whose F1 is within this of the best")
    ap.add_argument("--json", default="reports/threshold_sensitivity.json")
    a = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    y = np.load(root / "reports/scores/clean/test_labels.npy")
    grid = np.unique(np.round(np.linspace(0.001, 0.999, 999), 4))
    out = {"tol": a.tol, "models": {}}

    hdr = (f"{'model':16}{'tuned':>8}{'F1@tuned':>10}{'bestF1':>9}{'gap':>9}"
           f"{'plateau':>18}{'width':>8}{'confident':>11}{'spam in band':>14}")
    print(hdr); print("-" * len(hdr))
    for name, (rel, tuned) in MODELS.items():
        s = np.load(root / rel)
        f1s = np.array([metrics_at(y, s, t)["f1"] for t in grid])
        best = float(f1s.max())
        ok = grid[f1s >= best - a.tol]
        at_tuned = metrics_at(y, s, tuned)["f1"]
        conf = int(((s > 0.99) | (s < 0.01)).sum())
        sp = s[y == 1]
        in_band = int(((sp > 0.01) & (sp < 0.99)).sum())
        out["models"][name] = {
            "tuned_threshold": tuned, "f1_at_tuned": round(at_tuned, 4),
            "best_f1": round(best, 4), "tuning_gap": round(best - at_tuned, 4),
            "plateau": [float(ok.min()), float(ok.max())],
            "plateau_width": round(float(ok.max() - ok.min()), 4),
            "confident_scores": conf, "n": int(len(s)),
            "spam_in_band": in_band, "n_spam": int(len(sp)),
        }
        print(f"{name:16}{tuned:>8.4f}{at_tuned:>10.4f}{best:>9.4f}"
              f"{best - at_tuned:>+9.4f}{f'{ok.min():.3f}-{ok.max():.3f}':>18}"
              f"{ok.max() - ok.min():>8.3f}{f'{conf}/{len(s)}':>11}"
              f"{f'{in_band}/{len(sp)}':>14}")

    print("\nplateau = test-F1 within "
          f"{a.tol} of the best achievable; wider is more trustworthy.")
    print("gap     = what the val-tuned threshold cost against the best available.")
    print("confident = scores outside [0.01, 0.99]; a weak proxy, see the docstring.")
    print("spam in band = spam scores inside [0.01, 0.99], context only. NEITHER")
    print("  count predicts plateau width here -- LogReg has MORE spam in band than")
    print("  NB (49 vs 34) yet a wider plateau. What decides it is how tightly the")
    print("  spam scores cluster near the threshold, which a count does not capture.")
    print("  Treat plateau width as the measurement and do not infer it from these.")

    dest = root / a.json
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()
