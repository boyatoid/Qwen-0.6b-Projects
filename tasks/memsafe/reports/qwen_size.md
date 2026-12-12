# Qwen3-1.7B vs Qwen3-0.6B at the same recipe (Dec 12)

**Question.** Does a bigger base model find memory bugs better, with everything else held fixed?
If it does, 1.7B becomes a teacher for 0.6B (distillation), not a model to ship: the deployment
target is an 8 GB machine, and 1.7B is about 3× slower on CPU.

**Runs** (seed 42, PrimeVul only, LoRA r32/α64, lr 2e-4, 32k tokens per optimizer step,
`--select balanced`, **1 epoch each**: 2 epochs of 1.7B don't fit one 12 h Kaggle session):

| run | base | trainable params | micro-batch | train time (T4) | peak GPU memory |
|---|---|---|---|---|---|
| `qwen17-s42` | Qwen/Qwen3-1.7B | 34.9M / 1.76B | 8k tokens | 166 min (~1,000 tok/s) | 10.6 GiB |
| `qwen06-1ep-s42` | Qwen/Qwen3-0.6B | 20.2M / 0.62B | 16k tokens | 102 min (~1,600 tok/s) | 6.4 GiB |

The two micro-batch sizes differ only to fit memory; the optimizer step is 32k tokens in both.

**Job.** Kaggle `memsafe-qwen-size` v1 (notebook `memsafe_qwen_size.ipynb`, pinned to
`de1aa4e`), 4 h 5 min on 2 GPUs. Data checks passed (PrimeVul manifest, benchmark sha256).
Training and benchmark scoring all ended `rc=0`. The notebook's last cell, an in-job comparison
on PrimeVul test, crashed: with `--eval-limit 8000` the runs score only a fixed 8,550-row subset
of test, and `compare_models.py` expects the full split. Nothing was lost; the pre-registered
test uses the benchmark scores and was run here. The job is in the private Hugging Face repo
`boyatoid/memsafe-runs`.

## Pre-registered result (SecVulEval benchmark, 2,640 pairs)

Rule (PLAN.md, written before training): benchmark Δ length-balanced pair accuracy,
`qwen17-s42` − `qwen06-1ep-s42`; "helps" only if the paired-bootstrap 95% CI excludes 0.

| metric | qwen06-1ep-s42 | qwen17-s42 | Δ (1.7B − 0.6B) [95% CI] |
|---|---|---|---|
| **length-balanced pair accuracy** | 0.564 [0.541, 0.585] | 0.601 [0.579, 0.624] | **+0.037 [+0.009, +0.067]** |
| raw pair accuracy | 0.555 | 0.627 | +0.071 [+0.047, +0.095] |
| AUC | | | +0.011 [+0.003, +0.020] |
| AP | | | +0.009 [−0.001, +0.021] |

**Verdict: 1.7B helps.** At the same recipe and the same one epoch, the bigger model is better
on independent data, and on ranking as well as on pairs. One seed, a stated limitation.

**Secondary (pre-registered): the 1,159 GLM-confirmed benchmark pairs** (`secvul-verified`):
0.650 vs 0.580, Δ +0.070 [+0.023, +0.119]; ΔAUC +0.017 [+0.007, +0.028]. The gap doubles
where the labels are clean.

## Reported only (post hoc)

**Against our best model, `qwen-ctrl-s42` (0.6B, 2 epochs):**

| set | qwen-ctrl-s42 | qwen17-s42 | Δ [95% CI] |
|---|---|---|---|
| full benchmark, balanced | 0.621 | 0.601 | −0.020 [−0.051, +0.010] |
| confirmed pairs, balanced | 0.653 | 0.650 | −0.003 [−0.055, +0.049] |
| full benchmark, AUC | | | −0.005 [−0.013, +0.003] |

One epoch of 1.7B ties two epochs of 0.6B; it doesn't beat it. The 1-epoch 0.6B run (0.564) is
clearly undertrained against its own 2-epoch version (0.621), so part of 1.7B's lead is that it
learns faster per epoch. Whether 1.7B keeps a lead after 2 epochs is the open question.

**By length** (`length_balanced_pairs.py`): 1.7B gains mostly where the buggy side is shorter
(0.547 → 0.664); where the buggy side is longer it is slightly lower (0.581 → 0.538). The
1-epoch 0.6B run is unusual here (its two groups are nearly equal), so read this with care.

**PrimeVul validation** (selection set, ~270 pairs): 1.7B val AUC 0.759, pair 0.701, balanced
0.640; 0.6B 1 epoch 0.782, 0.660, 0.618. Within noise. The job's PrimeVul test numbers are on the
fixed 8,550-row subset, so they are not comparable to the baselines table and aren't used.

## What follows

- **Size is a lever**, at equal training. That makes distillation worth planning: 1.7B scores
  many unlabelled functions, and 0.6B (or the encoder) learns to copy those scores.
- **But a 1-epoch 1.7B isn't a better teacher than our best 0.6B yet.** Before distilling, the
  teacher should clearly beat `qwen-ctrl-s42`. The cheapest test: a second 1.7B epoch, resumed
  from this run's adapter (`--init-adapter`; the learning-rate schedule restarts, so it is close to
  but not the same as a 2-epoch run), about 3 h of GPU, then the same benchmark test
  against `qwen-ctrl-s42`.
- **Smaller models with the winning recipe** (user, Dec 12): once the recipe is settled
  (this test, cleaned labels, longer windows), re-test the 125M encoder with it, exported to ONNX
  to see whether it fits the 1 GB budget.
