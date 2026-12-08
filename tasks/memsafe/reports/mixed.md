# Mixed negatives on UniXcoder, 2 seeds (Kaggle job `memsafe-encoder-mixed`)

**Question.** The training-signal job ([`signal.md`](signal.md)) found two things:
- Matched negatives (same project, similar length) gave the most consistent buggy-vs-fixed
  signal: length-balanced pair accuracy 0.67 on valid and 0.66 on test.
- But they wrecked population ranking: AUC 0.56, against 0.78–0.82 for random negatives.

The idea tested here: if half of each epoch's negatives are matched and half random, the model
might keep both.

| run | negatives (`--neg-sampling`) | seed | kept epoch |
|---|---|---|---|
| `enc-bal-ctrl-s42` | random | 42 | 3 |
| `enc-mix-s42` | mixed: 9,972 matched + 9,972 random per epoch | 42 | 2 |
| `enc-bal-ctrl-s43` | random | 43 | 3 |
| `enc-mix-s43` | mixed | 43 | 2 |

**Settings.**
- Same as `enc-pv`: PrimeVul only, 3 epochs, max-len 1024, lr 2e-5.
- Every run keeps the epoch with the best **validation length-balanced pair accuracy**
  (`--select balanced`; AUC only breaks ties).
- Trainer [`train_qwen.py`](../scripts/train_qwen.py) via `train_encoder.py`, notebook pinned to
  commit `6cefba8`.
- The matched half behaves as in the signal job: 93.2% same project, median length ratio
  1.00.
- Train time: ~29.5 min per control and ~41.7 min per mixed run. The job took 103 min on 2 T4s.
- Files:
  - `runs/enc-bal-ctrl-s4?/` and `runs/enc-mix-s4?/` (metrics, train log);
  - `scores/enc-bal-ctrl-*` and `scores/enc-mix-*`;
  - every paired test in [`runs/mixed-job/`](runs/mixed-job/).

**The controls reproduce earlier runs.** Balanced selection kept the same epoch (3) as before.
- `enc-bal-ctrl-s42` matches `enc-pv` to within GPU nondeterminism: ΔAUC +0.003, 36 of 24,788
  test functions change side.
- `enc-bal-ctrl-s43` matches `enc-sig-ctrl` (ΔAUC +0.0001).
- So the controls are those two runs again, now with matching seeds.

**Pre-registered decision** (in `PLAN.md` before launch). Primary endpoint: the 2-seed pooled
test Δ length-balanced pair accuracy, mixed − control, with each seed paired to its own control.
Mixed **helps** only if all three hold:
1. the pooled Δbalanced CI excludes 0 (mixed better);
2. both same-seed Δbalanced point estimates are > 0;
3. the pooled ΔAUC CI lower bound is > −0.04 (ranking kept within seed noise).

## Validation (picks the epoch)

Length-balanced pair accuracy (`val_pair_bal`), raw pair accuracy and AUC per epoch, on the
selection subset: all 269 valid pairs, plus 3,000 random safe functions for AUC. The kept epoch
is in bold.

| run | epoch 1 | epoch 2 | epoch 3 |
|---|---|---|---|
| enc-bal-ctrl-s42 | 0.542 / 0.474 / 0.778 | 0.596 / 0.626 / 0.762 | **0.611 / 0.649 / 0.741** |
| enc-mix-s42 | 0.535 / 0.561 / 0.749 | **0.589 / 0.654 / 0.665** | 0.587 / 0.632 / 0.682 |
| enc-bal-ctrl-s43 | 0.562 / 0.463 / 0.781 | 0.575 / 0.623 / 0.775 | **0.613 / 0.662 / 0.768** |
| enc-mix-s43 | 0.595 / 0.621 / 0.737 | **0.617 / 0.664 / 0.670** | 0.585 / 0.649 / 0.689 |

On validation, mixed and control have **the same balanced pair accuracy** (0.589 and 0.617
against 0.611 and 0.613), and mixed has lower AUC.

## Test

95% CIs from 2,000 bootstrap resamples. The length-balanced column's CI resamples the
buggy-shorter (206) and buggy-longer (24) pairs separately.

| model | AUC | AP | **length-balanced pair acc** (bar 1) | raw pair acc | recall@5% | AUC Q1 (shortest) | stratified AUC | Spearman with length |
|---|---|---|---|---|---|---|---|---|
| TF-IDF (bar) | 0.838 | 0.131 | 0.466 [0.367, 0.571] | 0.485 | 0.374 | 0.512 | 0.658 | +0.62 |
| length | 0.810 | 0.068 | 0.500 | 0.121 | 0.316 | 0.609 | 0.560 | +1.00 |
| enc-bal-ctrl-s42 | 0.784 | 0.058 | 0.507 [0.412, 0.608] | 0.596 | 0.290 | 0.651 | 0.602 | +0.64 |
| enc-mix-s42 | 0.704 | 0.028 | **0.637 [0.542, 0.727]** | 0.633 | 0.145 | 0.643 | 0.592 | +0.46 |
| enc-bal-ctrl-s43 | 0.823 | 0.064 | 0.625 [0.526, 0.716] | 0.592 | 0.313 | 0.734 | 0.639 | +0.73 |
| enc-mix-s43 | 0.720 | 0.045 | **0.634 [0.534, 0.726]** | 0.679 | 0.277 | 0.586 | 0.602 | +0.25 |
| enc-sig-matched (seed 42, earlier) | 0.563 | 0.019 | 0.657 [0.563, 0.747] | 0.662 | 0.103 | 0.426 | 0.589 | −0.31 |

- **Stratified AUC** ranks vulnerable above safe *within* one project × length decile
  ([`stratified_auc.py`](../scripts/stratified_auc.py), post hoc, from the signal job).
- **Bar 1** (the length-balanced pair-accuracy CI lower bound > 0.5) is passed by both mixed runs
  and by the seed-43 control. It is not passed by the seed-42 control, i.e. enc-pv.
- **Bar 2** (beat TF-IDF on ranking) fails for all four. ΔAUC vs TF-IDF: −0.134 and −0.118 for
  mixed, −0.053 and −0.015 for control. ΔAP: −0.07 to −0.10 for all four.

### Paired tests (B − A, 95% CI; 2,000 bootstrap resamples)

| comparison | ΔAUC | ΔAP | Δ balanced pair acc | Δ raw pair acc |
|---|---|---|---|---|
| **mixed vs control, pooled over 2 seeds (primary)** | **−0.091 [−0.106, −0.078]** | −0.024 [−0.036, −0.018] | **+0.070 [+0.003, +0.143]** | +0.063 [+0.018, +0.105] |
| mixed vs control, seed 42 | −0.080 [−0.097, −0.064] | −0.030 [−0.045, −0.021] | +0.130 [+0.026, +0.232] | +0.038 [−0.019, +0.096] |
| mixed vs control, seed 43 | −0.103 [−0.125, −0.083] | −0.019 [−0.029, −0.012] | +0.009 [−0.098, +0.119] | +0.088 [+0.029, +0.148] |
| *control s43 vs control s42 (seed noise)* | +0.038 [+0.025, +0.053] | +0.007 [−0.002, +0.014] | +0.117 [−0.007, +0.240] | −0.004 [−0.058, +0.050] |
| enc-mix-s42 vs enc-sig-matched | +0.141 [+0.120, +0.164] | +0.009 [+0.005, +0.012] | −0.019 [−0.120, +0.085] | −0.029 [−0.090, +0.029] |
| enc-mix-s43 vs enc-sig-matched | +0.157 [+0.136, +0.180] | +0.026 [+0.019, +0.037] | −0.023 [−0.126, +0.071] | +0.017 [−0.046, +0.077] |

The "pooled" statistic is the mean over seeds of (mixed_s − control_s), on shared resamples
(`compare_models.py --pool`). The notebook's per-seed tests reproduce exactly when re-run locally.

## Verdict (pre-registered rule)

| criterion | result | met? |
|---|---|---|
| 1. pooled Δbalanced CI excludes 0 | +0.070 [+0.003, +0.143] | yes (barely) |
| 2. both same-seed Δbalanced > 0 | +0.130 and +0.009 | yes |
| 3. pooled ΔAUC CI lower bound > −0.04 | −0.091 [−0.106, −0.078] | **no** |

**Mixed negatives do not help.** They trade population ranking (about −0.09 AUC, roughly half of
what fully matched negatives lost) for a pair-accuracy gain that only just clears zero.

## Reading the result (post hoc)

The analyses below were chosen after seeing the numbers.

1. **The pair gain is fragile.**
   - Almost all of it comes from seed 42, where the control scored unusually low on test
     (0.507). At seed 43 the gain is +0.009.
   - On validation, mixed and control are tied.
   - Two controls with the same recipe differ by +0.117 on test balanced accuracy, more than the
     pooled effect.
   - The metric is coarse: the 24 buggy-longer test pairs carry half its weight, so one pair
     moves it by ~0.02.
2. **Mixing removes reliance on length but doesn't add bug signal.**
   - Spearman with length falls from +0.64/+0.73 (control) to +0.46/+0.25 (mixed).
   - Stratified AUC, which holds project and length fixed, does not go up: 0.592/0.602 against
     0.602/0.639.
   - So most of the AUC loss is the length cue being taken away, and nothing replaces it.
3. **Against fully matched negatives,** mixing recovers +0.14–0.16 AUC at no measurable pair cost.
   But it is still well below length alone (0.81) and TF-IDF (0.84).
4. **Balanced selection changed nothing for random negatives** (both controls kept epoch 3, as
   before). For mixed it kept epoch 2, which has the lowest AUC of the three.

**Where this leaves the encoder.**
- No training-signal change tried so far (matched, rename, line loss, all three, mixed) is a
  demonstrated improvement over plain random negatives.
- Random-negative models are the better scanners (AUC, AP, recall@5%).
- Their buggy-vs-fixed signal is real but small and seed-dependent: balanced 0.51–0.63 across two
  seeds.

## Next (proposals; nothing launched)

- **Two-stage scoring** (CPU only, about 10 min). Rank with a random-negative model or TF-IDF,
  then re-rank within the top slice with a mixed or matched model.
  - This uses each model for what it does best and needs no GPU.
  - Pre-register the slice size on validation.
- **More pairs before more GPU runs.** The metric that decides is too noisy at 24 buggy-longer
  test pairs.
  - A second paired benchmark (CVEfixes/MegaVul memory-CWE pairs from projects outside
    PrimeVul's splits) would make the next comparison decisive.
  - This is a data task, CPU only.
- **Seed averaging.** Averaging the two control seeds' scores is free, since both are already
  scored, but any gain from it would be post hoc. Report it as such, or pre-register it for the
  next pair of runs.
- **Held-out line-hit check** for the `enc-sig-lines` token head (still pending from
  [`signal.md`](signal.md)).
