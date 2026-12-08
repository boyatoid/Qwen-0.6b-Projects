# Phase 3: baselines, the bar Qwen has to clear

> **Correction (Dec 8, [`signal.md`](signal.md)):** pair accuracy *can* be inflated by length.
> "Longer is buggy" scores 0.121, but the inverse rule "shorter is buggy" scores **0.879**,
> because fixes usually add code. A pair loss can teach that rule. `metrics.py` now also reports
> **length-balanced pair accuracy**: the mean over buggy-shorter and buggy-longer pairs, where
> both length rules and a coin score 0.5. **Bar 1 now uses it** (decided Dec 8, before the
> mixed-negatives job), and new runs select their epoch on it (`--select balanced`).

Reproduce:
```bash
python3 tasks/memsafe/scripts/train_baseline.py        # ~12 min, 4 CPUs
python3 tasks/memsafe/scripts/run_static_analyzers.py  # ~25 min (cppcheck dominates)
python3 tasks/memsafe/scripts/compare_models.py --b tfidf --all
```
Numbers: [`baselines.json`](baselines.json), [`static_analyzers.json`](static_analyzers.json),
[`compare_tfidf.json`](compare_tfidf.json). All metrics come from `scripts/metrics.py`, which the
Kaggle finetunes will import too.

**Test set:** PrimeVul test, 24,502 functions, 310 with memory bugs (1.27%), 240
vulnerable/patched pairs. Thresholds are tuned on PrimeVul valid. CIs are 95% bootstraps
(2,000 resamples, stratified; pairs are resampled as units).

## Results

| Model | AUC | AP | **Pair acc** | F1 @ thr | Recall @ top 5% | Unseen-project AUC |
|---|---|---|---|---|---|---|
| majority | 0.500 | 0.013 | 0.500 | 0.025 | 0.050 | 0.500 |
| **length only** (no training) | 0.810 [0.787, 0.831] | 0.068 | **0.121** [0.083, 0.160] | 0.127 | 0.316 | 0.827 |
| cppcheck (memory ids) | 0.514 [0.505, 0.524] | 0.019 | 0.500 | 0.025 | 0.076 | 0.512 |
| flawfinder (buffer/integer) | 0.581 [0.557, 0.607] | 0.020 | 0.502 [0.492, 0.513] | 0.073 | 0.172 | 0.619 |
| **TF-IDF + LogReg** (PrimeVul) | **0.838** [0.816, 0.859] | **0.131** [0.101, 0.170] | 0.485 [0.421, 0.546] | 0.192 [0.152, 0.232] | **0.374** | 0.794 |
| TF-IDF + Juliet clean (capped 1:1) | 0.835 [0.812, 0.856] | 0.125 | 0.500 [0.438, 0.563] | 0.205 | 0.365 | 0.808 |
| Juliet only, clean | 0.527 [0.496, 0.559] | 0.013 | 0.560 [0.496, 0.623] | 0.026 | 0.045 | 0.644 |
| Juliet only, **shortcut** (control) | 0.706 [0.678, 0.733] | 0.031 | 0.481 [0.421, 0.544] | 0.079 | 0.197 | 0.742 |

The unseen-project subset has 36 vulnerable functions and 34 pairs, so read that column as a direction only.

**Bug-type prediction** (TF-IDF, among truly vulnerable test functions): macro-F1 0.42.
By class: oob 0.72, null_deref 0.42, double_free 0.38 (12 examples), int_overflow 0.36,
uaf 0.23.

## What this says

**1. Nothing here can tell a bug from its fix.** No model's pair-accuracy CI excludes 0.5.
- TF-IDF is the best ranker (AUC 0.838, significantly above length: ΔAUC +0.029
  [+0.008, +0.050]), but on pairs it gets 0.485.
- Its strict "flag the bug, not the fix" rate (PrimeVul's P-C) is 0.4%.
- It recognises *what risky code looks like* (big parsers, buffer handling), not *where the
  bug is*. **The real target for Qwen is pair accuracy with a CI above 0.5.** On AUC alone,
  length gets 0.81 for free.

**2. Length is almost the whole unpaired signal.**
- Length only: AUC 0.810. Inside a pair it is right 12% of the time, because fixes add code.
- TF-IDF scores correlate with length (Spearman 0.62).
- Within length quartiles, TF-IDF keeps AUC 0.70–0.78 (Q2–Q4) but has none in the shortest
  quartile (0.51). There is some signal beyond size, but less than the headline suggests.

**3. Synthetic Juliet doesn't transfer to real code.**
- Trained on clean Juliet, TF-IDF separates Juliet's own valid set almost perfectly
  (AUC 0.9998: the templates are easy) and real code barely at all (0.527).
- Adding capped Juliet to PrimeVul changes nothing measurable (ΔAUC −0.003 [−0.008, +0.002]).
- Juliet may still help a model that learns semantics rather than tokens. Phase 4 should test
  it as an ablation, not assume it.

**4. The shortcut control shows a giveaway leaking into real-code results.**
- Trained on Juliet *with* its giveaways, the model scores 0.706 AUC on PrimeVul, better than
  the clean-Juliet model.
- What it learned is "has comments → vulnerable". In Juliet, vulnerable functions carry `FLAW`
  comments. In PrimeVul, functions with comments are 5× more likely to be vulnerable (2.5% vs
  0.5%), mostly because they're longer.
- Its scores track length (Spearman 0.58). Within length bands its AUC falls to 0.26–0.60, and
  its pair accuracy is 0.481.
- A headline AUC can be earned entirely by a giveaway. That's another reason pairs and
  length bands are the reported metrics.

**5. Static analysers can't work on isolated functions.**
- cppcheck can't parse 36% of test functions without their headers (implicit-`int` returns,
  `syntaxError`, `unknownMacro`). It raises a memory finding on only 111 functions.
- flawfinder flags `memcpy`/`strcpy`-style calls everywhere.
- Both are near chance here, which is partly unfair to them: they're built for whole
  projects. It's the same context the models get. The Phase 5b caller-lift test runs
  cppcheck on whole files (from `file_info.json`), where it has a fair chance.

## McNemar caveat
`compare_models.py` reports McNemar on thresholded decisions, but here the valid-tuned
thresholds sit at very different operating points: cppcheck's threshold flags everything,
TF-IDF's flags 327 functions. So McNemar mostly compares operating points, not models. **Use
the paired-bootstrap ΔAUC / ΔAP / Δpair_acc for model comparisons.**

## The bar for Phase 4 (Qwen3-0.6B on Kaggle)

| | Must beat (paired bootstrap) | Current best |
|---|---|---|
| **Length-balanced pair accuracy** (bar 1 since Dec 8) | CI lower bound > 0.5 | none (TF-IDF 0.466) |
| Pair accuracy (raw; reported next to it only) | – | none (TF-IDF 0.485) |
| AUC | TF-IDF | 0.838 |
| AP | TF-IDF | 0.131 |
| Recall @ top 5% | TF-IDF | 0.374 |
| AUC within the shortest length quartile | > 0.5 | TF-IDF 0.51 |

Also required for every Qwen run: report with and without Juliet (clean, capped), and run
the shortcut control once.
