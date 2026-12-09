# Teaching bug patterns: synthetic-bug curriculum and clean MegaVul pairs (UniXcoder, 2 seeds)

Kaggle job `memsafe-encoder-mutation` (code `976d5b1`). Its data came from the Kaggle datasets
`boyatoid/memsafe-combined-jmps` and `boyatoid/memsafe-mutations`. The job's first cell
checked every file against the committed manifests, including `reports/mutations.json`.

- All 6 runs ended `rc=0`, after 2 h 25 min of wall time on 2 T4s.
- Weights, scores and logs are in the private Hugging Face repo `boyatoid/memsafe-runs`,
  under `jobs/encoder-mutation/`.
- The decision rule and the secondary analyses were written into PLAN.md before launch.
- Every local re-run of the pooled tests reproduces the job's JSON exactly.

## Runs

Settings for all runs: UniXcoder, `--select balanced`, random negatives, and the enc-pv
settings. Only the training data and the starting weights change.

| run | training | seeds | train min / run | kept epoch |
|---|---|---|---|---|
| `enc-bal-ctrl` (existing control) | PrimeVul train (1,881 pairs), 3 epochs | 42, 43 | about 30 | 3, 3 |
| `enc-mut` | synthetic bugs only (9,217 pairs), 2 epochs, short first | 42, 43 | about 17 | 1, 1 |
| `enc-mut-cur` | starts from `enc-mut`, then the control recipe on PrimeVul | 42, 43 | about 28 | 2, 2 |
| `enc-mv1` | PrimeVul + the 1,334 MegaVul pairs from 1-function commits (3,215 pairs) | 42, 43 | about 40 | 2, 1 |

**Short first** means that in epoch 1 of `enc-mut`, only functions of at most 1,000
characters are used: 5,061 pairs, plus twice as many random PrimeVul safe functions as
negatives. Epoch 2 uses all of them. The synthetic bugs are described in
[`mutations.md`](mutations.md).

## Primary results: neither recipe helps

The endpoint is length-balanced pair accuracy on the SecVulEval benchmark (2,640 pairs). It is
pooled over seeds as mean_s(B_s − control_s), on shared resamples.

| recipe | pooled Δ balanced | seed 42 | seed 43 | verdict |
|---|---|---|---|---|
| **curriculum** (`enc-mut-cur`) | **+0.012 [−0.007, +0.030]** | +0.015 [−0.007, +0.039] | +0.009 [−0.019, +0.036] | does not help |
| **clean MegaVul** (`enc-mv1`) | **−0.001 [−0.018, +0.015]** | +0.003 [−0.020, +0.026] | −0.005 [−0.029, +0.020] | does not help |

To count as helping, a recipe needs the pooled CI to exclude 0 AND both seeds to gain.

- **The curriculum** gains in both seeds, but the pooled CI includes 0, so by the rule it does
  not help. At most it adds about 0.01–0.03.
- **Clean MegaVul pairs** do nothing. Label noise was not what held back the earlier MegaVul
  run ([`megavul.md`](megavul.md)).

Other pooled benchmark metrics:
- **Curriculum:** AUC +0.002 [−0.005, +0.011]; raw pair accuracy −0.012 [−0.026, +0.004].
- **Clean MegaVul:** AUC −0.001 [−0.007, +0.005]; raw pair accuracy −0.025 [−0.038, −0.011].
  Raw pair accuracy rewards "shorter is buggy" (it scores 0.756 on its own), so a drop there
  with the balanced score flat means less leaning on length.

## Secondary results (reported, no decision)

### Do synthetic bugs alone transfer to real bugs?

| model | benchmark balanced | buggy shorter | buggy longer |
|---|---|---|---|
| `enc-bal-ctrl-s42` / `s43` (real pairs) | 0.581 / 0.578 | 0.600 / 0.586 | 0.562 / 0.570 |
| `enc-mut-s42` / `s43` (synthetic only) | 0.552 / 0.534 | 0.572 / 0.563 | 0.532 / 0.506 |
| `enc-mut-cur-s42` / `s43` (synthetic, then real) | 0.596 / 0.587 | 0.580 / 0.534 | 0.613 / 0.639 |
| `enc-mv1-s42` / `s43` | 0.584 / 0.574 | 0.564 / 0.521 | 0.604 / 0.626 |
| TF-IDF trained on the synthetic bugs (`tfidf-mut`) | 0.588 [0.565, 0.610] | 0.621 | 0.555 |
| TF-IDF trained on PrimeVul | 0.510 | | |

- **Partly.** Both synthetic-only seeds pass bar 1, with CI lower bounds of 0.530 and 0.512.
  But they are below the controls: pooled −0.037 [−0.060, −0.014].
- **The encoder does worse with the synthetic bugs than TF-IDF does.** On the same training
  data, the synthetic-only encoders trail `tfidf-mut` by −0.045 [−0.071, −0.018] (pooled).
- **After real-data training, the curriculum model ties `tfidf-mut`:** +0.004
  [−0.024, +0.030]. A bag of n-grams trained on synthetic bugs, with no real bug at all,
  matches the best encoder recipe here.

### Held-out synthetic bugs (707 pairs from projects not in the synthetic training set)

| model | balanced pair accuracy |
|---|---|
| `tfidf-mut` | 0.949 [0.927, 0.967] |
| `enc-mut-s42` / `s43` | 0.896 / 0.847 |
| `enc-mut-cur-s42` / `s43` | 0.902 / 0.879 |
| `enc-mv1-s42` / `s43` | 0.599 / 0.668 |
| `enc-bal-ctrl-s42` / `s43` (scored on CPU) | 0.594 / 0.625 |

The controls were scored on CPU (`score_model.py`). As a check, `enc-mut-cur-s42` was
re-scored on CPU too: max |Δ| from the Kaggle GPU scores is 0.0013, and 705 of 707 pair orders
are the same.

- **Stage 1 worked.** Both seeds are above the pre-registered 0.8 floor, so the curriculum
  result does say something about the synthetic bugs.
- **Stage 2 does not erase what stage 1 learned.** After 3 epochs on PrimeVul, the
  curriculum models still catch 0.88–0.90 of the held-out synthetic bugs, against 0.59–0.63
  for the controls trained the same way from the base model.

By mutator (pair accuracy; the full table is `runs/mutation/mutvalid.json`):

| mutator | n | `tfidf-mut` | `enc-mut-cur` (s42 / s43) | `enc-mv1` (s42 / s43) | `enc-bal-ctrl` (s42 / s43) |
|---|---|---|---|---|---|
| `loop_le` (`<` → `<=` in a loop bound) | 167 | 1.000 | 0.988 / 0.796 | **0.024 / 0.126** | **0.012 / 0.060** |
| `index_plus1` | 125 | 1.000 | 0.984 / 0.952 | 0.688 / 0.896 | 0.624 / 0.720 |
| `free_early` (use after free) | 107 | 0.374 | 0.785 / 0.654 | 0.467 / 0.477 | 0.364 / 0.486 |
| `size_plus1` | 97 | 0.948 | 0.866 / 0.866 | 0.680 / 0.814 | 0.629 / 0.732 |
| `rm_bounds_check` | 65 | 0.923 | 0.923 / 0.985 | 0.908 / 0.892 | 0.908 / 0.908 |
| `narrow_size` | 58 | 1.000 | 0.552 / 0.655 | 0.466 / 0.448 | 0.655 / 0.517 |
| `rm_null_check` | 41 | 0.976 | 0.927 / 0.902 | 0.902 / 1.000 | 0.854 / 0.927 |
| `rm_overflow_check` | 29 | 0.966 | 1.000 / 0.966 | 0.966 / 1.000 | 0.966 / 1.000 |

- **Models trained only on real pairs get the off-by-one loop backwards.** They rank `i < n`
  as buggier than `i <= n` in 87–99% of pairs, the controls included, so this comes from
  real-data training, not from MegaVul. Removed checks they catch about as well as the
  curriculum models do. Real fix data teaches "a missing check is a bug" but not "this bound
  is one too far".
- **The encoder beats TF-IDF on use after free** (`free_early`, 0.65–0.95 vs 0.37), the one
  mutator that needs more than a local token change. **It loses on `narrow_size`**
  (`size_t` → `int`), which TF-IDF finds from the one changed type token.

### Benchmark subsets (pooled Δ balanced vs control)

| subset | n pairs | curriculum | clean MegaVul |
|---|---|---|---|
| all | 2,640 | +0.012 [−0.007, +0.030] | −0.001 [−0.018, +0.015] |
| CVEs 2023–2024 | 1,084 | −0.000 [−0.030, +0.028] | −0.010 [−0.037, +0.018] |
| projects not in PrimeVul train | 539 | +0.015 [−0.039, +0.067] | −0.017 [−0.066, +0.031] |
| pairs from 1-function commits | 763 | −0.004 [−0.041, +0.034] | +0.005 [−0.029, +0.041] |

On the 1-function-commit pairs, which have the cleanest labels, every model on the benchmark
scores 0.54–0.63, with overlapping CIs. The cleaner slice does not separate the recipes.

### PrimeVul test (pooled vs control; 240 pairs, 24 with the buggy side longer)

| recipe | Δ balanced | Δ AUC | Δ AP |
|---|---|---|---|
| curriculum | −0.025 [−0.095, +0.045] | −0.011 [−0.021, −0.000] | −0.004 [−0.013, +0.004] |
| clean MegaVul | +0.048 [−0.020, +0.115] | −0.007 [−0.014, −0.000] | +0.002 [−0.002, +0.006] |
| synthetic only | −0.027 [−0.098, +0.053] | −0.199 [−0.225, −0.174] | −0.045 [−0.063, −0.034] |

- **Bar 2 (beat TF-IDF on PrimeVul test) still fails for every run.**
  - Curriculum: ΔAUC −0.048 / −0.041 and ΔAP −0.072 / −0.076.
  - Clean MegaVul: ΔAUC −0.042 / −0.040 and ΔAP −0.063 / −0.073.
- **Synthetic-only models rank real functions badly** (AUC 0.59–0.62). They never saw a real
  vulnerable function, so they have no idea which code is vulnerable in general, only which of
  two versions is buggier.

## Post hoc observations (not pre-registered)

- **The second synthetic epoch overfits.**
  - Training pair loss fell to 0.18–0.21 in epoch 2.
  - Over the same epoch, real-validation balanced accuracy fell: 0.678 → 0.573 (s42) and
    0.571 → 0.500 (s43).
  - Both seeds kept epoch 1, the short-functions-only epoch. So `enc-mut-cur` started from
    weights that had seen only 5,061 short synthetic pairs.
  - The encoder seems to learn traces of the edits that don't carry over to real code. This
    may be why it trails TF-IDF on the same data.
- **By bug class** (5 classes × 2 recipes, not corrected for multiple comparisons):
  - Curriculum: oob +0.034 [+0.009, +0.059], both seeds positive. 59% of the synthetic bugs
    are oob.
  - Curriculum: int_overflow −0.057 [−0.116, +0.005]. Only 8% of the synthetic bugs are
    int_overflow.
  - Clean MegaVul: null_deref +0.042 [+0.005, +0.082]; int_overflow −0.095 [−0.135, −0.053].
  - The curriculum's gain lands where the synthetic bugs are densest. That fits the injected
    patterns being learned, and suggests that more mutators for the thin classes could help.
    Treat it as a lead only.
- **The best encoder on the benchmark is now `enc-mut-cur-s42` (0.596).** It is within noise
  of every other encoder, and of `qwen-pv` (0.601).
- **Model rankings still disagree between benchmarks.** The Spearman correlation between
  PrimeVul test and the benchmark, over 26 fine-tuned models, is now +0.29 [−0.16, +0.68].
  It was +0.25 over 16.

## Caveats

- **Steps.** Stage 2 of the curriculum runs exactly the control recipe: 240 steps × 3 epochs.
  It starts from `enc-mut`'s kept epoch 1, which is 98 steps on short synthetic pairs. The
  clean MegaVul run takes 366 steps per epoch, 1.5× the control's.
- **Encoder only.** Qwen may use synthetic bugs better, but untested.
- **The synthetic bugs are simple.** They are single-edit injections from 11 mutators, with
  few `double_free` (118) or `int_overflow` (818) pairs. The hand check found 45 of 50 clear
  bugs, but "clear" here means a reviewer would flag the edit, not that it is reachable.

## What follows

By the pre-registered branches, neither the curriculum nor the clean MegaVul pairs helps. That
points to **"measure GLM 5.3 on the benchmark before any distillation"**. Two results soften
that branch:
- the curriculum gains in both seeds and is concentrated in oob, the best-covered class;
- the synthetic bugs teach something real data does not (off-by-one bounds).

Cheap next steps (CPU or no GPU, nothing launched):
1. **Measure the ceiling:** GLM 5.3 on a benchmark sample. This was pre-registered as the
   next step.
2. **Combine scores, as a CPU experiment:** rank-average `tfidf-mut` with an encoder, with the
   weight fit on PrimeVul valid only. The two catch different mutators, and `tfidf-mut` costs
   nothing to run.

GPU steps, only after the user agrees:
3. **Fix the stage-1 overfitting:** one synthetic epoch (or mixed short and long), with
   synthetic and real pairs mixed in one stage, plus more mutators for int_overflow and
   double_free.
4. **A Qwen run on the curriculum**, if step 3 shows a gain the rule accepts.

## Files

- `reports/runs/enc-{mut,mut-cur,mv1}-s4{2,3}/` (metrics, logs)
- `reports/runs/mutation-job/` (job summary, comparisons, pooled tests as run on Kaggle)
- `reports/runs/mutation/` (pooled PrimeVul-test tests, the benchmark subsets per recipe,
  comparisons with `tfidf-mut`, the held-out mutant table)
- `reports/runs/secvul/{pooled,enc-*}_{mut,mut-cur,mv1}*` (benchmark tests)
- `reports/scores/enc-{mut,mut-cur,mv1}-*` (valid, test, benchmark, held-out mutants)
- `reports/scores/tfidf-mut_{mutvalid,secvul,test}.npy` (`mutation_baseline.py --save-scores`)
- `reports/scores/enc-bal-ctrl-s4{2,3}_mutvalid.npy` (CPU-scored)
- `reports/length_balanced_{pairs,secvul}.json` (rows added)
- `reports/secvul_subsets.json` (new subset: `one_fn_commit`)
