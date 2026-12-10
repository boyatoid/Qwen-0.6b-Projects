# Blending a model with the synthetic-bug TF-IDF (Dec 10, CPU only)

**Question.** `tfidf-mut` is a TF-IDF classifier trained only on the synthetic bug pairs. It
catches injected bugs far better than any encoder (held-out balanced 0.949), and on real
pairs it ties them (0.588 on the benchmark). If the two make different mistakes, a blend could
beat both.

**Blend:** `s = w·pct(model) + (1−w)·pct(tfidf-mut)`, where pct is the percentile rank within
the split. The rule was written in PLAN.md and pushed (`393eb94`) before any blended score was
computed. Script: [`scripts/combine_scores.py`](../scripts/combine_scores.py).

Checks:
- At w = 1 and w = 0 the script reproduces each input model's own benchmark, test and mutant
  scores exactly.
- `mutation_baseline.py` now also writes PrimeVul valid scores for `tfidf-mut`. Its JSON and
  its other score files are byte-identical on rerun.
- The refreshed `length_balanced_*.json` and `secvul_subsets.json` keep every existing value.
  The blends are excluded from the Q3 rank correlation, which stays at +0.294.

## Pre-registered results (fixed w = 0.5, SecVulEval benchmark, 2,640 pairs)

Δ length-balanced pair accuracy, blend minus the model alone (paired bootstrap; pooled = mean
over seeds of the per-seed differences):

| question | Δ [95% CI] | per seed | verdict |
|---|---|---|---|
| **primary:** `enc-mut-cur` + tfidf-mut | +0.012 [−0.006, +0.030] | +0.002, +0.022 | **does not help** |
| `enc-bal-ctrl` + tfidf-mut | **+0.025 [+0.007, +0.044]** | +0.012, +0.039 | **helps** |
| `qwen-pv` + tfidf-mut | **+0.023 [+0.001, +0.045]** | (one model) | **helps** (barely) |

Absolute scores:

| model | alone | blend (w = 0.5) |
|---|---|---|
| `qwen-pv` | 0.601 [0.578, 0.624] | **0.624 [0.600, 0.646]** |
| `enc-bal-ctrl-s42` / `s43` | 0.581 / 0.578 | 0.593 / 0.617 |
| `enc-mut-cur-s42` / `s43` | 0.596 / 0.587 | 0.599 / 0.609 |
| `tfidf-mut` | 0.588 | — |

- **`bl-qwen-pv` scores 0.624, the highest of any model on this benchmark so far.** It also
  beats `tfidf-mut` alone, by +0.036 [+0.014, +0.057].
- **The primary blend fails for an expected reason.** The curriculum encoder already learned
  from the same synthetic bugs, so it shares more of tfidf-mut's knowledge and gains less. The
  models trained only on real pairs gain about twice as much.
- ΔAUC on the benchmark is small and not resolved for every blend (+0.006 to +0.008).

## Where the gain comes from (subsets, reported only)

Pooled Δ for the ctrl blend; the other two blends show the same pattern:

| subset | pairs | Δ [95% CI] |
|---|---|---|
| projects PrimeVul never trained on | 539 | **+0.172 [+0.120, +0.221]** |
| CVEs from 2023–24 | 1,084 | **+0.093 [+0.064, +0.121]** |
| int_overflow | 370 | +0.105 [+0.059, +0.152] |
| null_deref | 466 | +0.042 [+0.003, +0.084] |
| projects seen in training | 2,101 | −0.005 [−0.024, +0.015] |
| fixes that touched one function | 763 | −0.006 [−0.049, +0.036] |

- **All of the gain is on code unlike the training data.** On projects PrimeVul trained on,
  the blend changes nothing. On unseen projects, `bl-qwen-pv` scores 0.750 against 0.634 for
  Qwen alone.
- `tfidf-mut` is strong on exactly that slice: 0.742 on unseen projects against 0.557 on seen
  ones. The fine-tuned models are the reverse, so they partly learn project style.
- **Caveat, post hoc:** why the synthetic-bug TF-IDF does so well on unseen projects isn't
  explained yet. Those pairs may simply have simpler, check-adding fixes. Treat this as a lead.

## Secondary results (reported only)

- **w tuned on PrimeVul valid.** It picked 0.50 / 0.95 (mut-cur), 0.60 / 0.70 (ctrl) and 0.35
  (Qwen). The tuned blends gain less on the benchmark than the fixed 0.5: +0.005 pooled for
  mut-cur and +0.017 for Qwen, neither resolved. Valid doesn't predict the right weight here,
  so the fixed 0.5 stays.
- **Held-out synthetic bugs.** The blends score 0.94–0.96, against 0.59–0.63 for the
  real-data models alone.
- **PrimeVul test: ranking gets much worse.** `bl-qwen-pv` has AUC 0.727 against 0.824 for
  Qwen alone (Δ −0.098 [−0.117, −0.078]), and AP 0.036 against 0.056.
  - The reason: `tfidf-mut` can't rank functions at all (test AUC 0.514). It learned what a
    bug edit looks like, not which functions in a repo tend to be buggy.
  - **Bar 2** (beat TF-IDF on ranking) fails by more than before.
  - So the blend is a **pair** tool, for judging a specific function or change. It isn't a
    whole-repo ranker.
- **GLM 5.3 blend (exploratory).** `enc-mut-cur-s42` + `glm53-low` gives Δ balanced −0.009,
  not resolved. It does lift benchmark AUC by +0.022 [+0.013, +0.031], and scores 0.643 on
  single-function fixes.

## What it means

1. **A cheap second scorer already helps** models trained on real data, by +0.023 to +0.025.
   It costs nothing at inference: TF-IDF runs in microseconds. This is the first working piece
   of the ranked-choice harness idea.
2. **It is not free everywhere.** It costs whole-repo ranking on PrimeVul. A harness should
   rank with the model alone, then use the blend to judge the top candidates, or to compare a
   function before and after a change.
3. **The synthetic bugs carry real signal the neural models don't use.** That signal is
   strongest on unfamiliar projects. It supports training Qwen on the synthetic stage (the
   pending curriculum job), and it gives that job a clear secondary question: does the
   curriculum Qwen close the unseen-project gap on its own?

Files: `reports/scores/bl-*`, `blt-*`; `reports/runs/combine/` (per-blend metrics with the
chosen w, the paired tests, and the subset deltas).
