# Qwen3-0.6B: synthetic-bug curriculum vs a plain PrimeVul control (Dec 10)

**Question.** Does Qwen make better use of the synthetic bug pairs than the encoder did? The
encoder curriculum gave +0.012 [−0.007, +0.030] ([mutation_job.md](mutation_job.md)). The
earlier pre-registration said a Qwen run follows only if the encoder curriculum helped; running
it anyway was the user's call, recorded in PLAN.md before launch.

**Runs** (seed 42, `qwen-pv` settings: LoRA r32/α64, 16k tokens per batch, 2 epochs on
PrimeVul, `--select balanced`):

| run | training |
|---|---|
| `qwen-mut-s42` | stage 1: synthetic bug pairs, short functions only (≤ 1,000 chars), 1 epoch |
| `qwen-mut-cur-s42` | stage 2: PrimeVul from stage 1's adapter (`--init-adapter`) |
| `qwen-ctrl-s42` | PrimeVul from a fresh LoRA, in parallel on the second GPU |

**Jobs.**
- Training: Kaggle `memsafe-qwen-mutation` v1 (notebook pinned to `87e146f`), 4 h 51 min, every
  run `rc=0`.
- Benchmark scoring ran out of GPU memory. The launcher gave Qwen a 32k-token scoring batch,
  where the earlier scoring job used 16k. Fixed in `d823e94`.
- The two finished adapters were re-scored by a scoring-only job,
  `memsafe-score-qwen-mutation` v1 (pinned to `d823e94`, about 26 min on GPU):
  - the benchmark was rebuilt and matched the committed manifest;
  - re-scoring 600 PrimeVul valid rows of `qwen-ctrl-s42` matched the stored scores (max |Δ|
    1.5e-3, mean 4e-5, fp16 rounding), with 0 of 269 pairs changing order.
- Both jobs are in the private Hugging Face repo `boyatoid/memsafe-runs`.

## Pre-registered result (SecVulEval benchmark, 2,640 pairs)

Δ length-balanced pair accuracy, `qwen-mut-cur-s42` minus `qwen-ctrl-s42` (paired bootstrap):
**−0.013 [−0.038, +0.013]**. By the rule (it helps only if the CI excludes 0), **the curriculum
does not help Qwen.** One seed per arm, as stated in advance.

| model | benchmark length-balanced [95% CI] | buggy shorter | buggy longer | AUC Δ vs ctrl |
|---|---|---|---|---|
| `qwen-ctrl-s42` | **0.621 [0.598, 0.643]** | 0.683 | 0.560 | — |
| `qwen-mut-cur-s42` | 0.608 [0.586, 0.630] | 0.606 | 0.611 | +0.006 [−0.005, +0.016] |
| `qwen-pv` (earlier run) | 0.601 [0.578, 0.624] | 0.645 | 0.556 | |
| `enc-mut-cur-s42` | 0.596 [0.575, 0.618] | 0.580 | 0.613 | |
| `enc-bal-ctrl-s42` | 0.581 [0.558, 0.602] | 0.600 | 0.562 | |
| `tfidf-mut` | 0.588 [0.565, 0.610] | 0.621 | 0.555 | |

- **Raw pair accuracy** is clearly worse with the curriculum (−0.042 [−0.063, −0.020]). That's
  because it removes the "shorter is buggy" lean: the curriculum model is equally good in both
  length directions (0.606 / 0.611), the control isn't (0.683 / 0.560). The encoder curriculum
  did the same.
- **`qwen-ctrl-s42` is the best single model on the benchmark so far** (0.621).
- **Bar 1** (length-balanced CI above 0.5) passes for both runs, on the benchmark and on PrimeVul
  test.

## Secondary results (reported, not pre-registered as decisions)

**Stage 1 alone does not transfer to real code.** On the PrimeVul validation subset, `qwen-mut-s42`
scores 0.497 length-balanced (chance), and AUC 0.55 on its 600-row test subset. The encoder's
stage 1 also stayed near chance.

**PrimeVul test** (24,502 functions, 240 pairs):

| model | length-balanced pair acc | AUC | AP |
|---|---|---|---|
| `qwen-ctrl-s42` | 0.712 [0.612, 0.801] | 0.824 | 0.062 |
| `qwen-mut-cur-s42` | 0.690 [0.590, 0.785] | **0.723** | 0.036 |
| `qwen-pv` | 0.642 [0.544, 0.740] | 0.824 | 0.056 |
| TF-IDF (bar 2) | — | 0.838 | 0.131 |

- The curriculum **costs whole-set ranking on PrimeVul**: AUC −0.101 [−0.124, −0.079] vs the
  control. Part of it is selection: the balanced rule kept its epoch 1 (valid balanced 0.686 vs
  0.655 at epoch 2), while epoch 2 had the higher valid AUC (0.779 vs 0.709). The control kept
  epoch 2. On the benchmark, AUC is not hurt (+0.006).
- **Bar 2** (beat TF-IDF on ranking) still fails: AP is lower than TF-IDF's for both runs
  (control −0.069 [−0.106, −0.039]); the control ties it on AUC (−0.014 [−0.040, +0.011]).
- The control and `qwen-pv` are the same recipe with a different seed and selection rule. On
  PrimeVul test they don't differ: length-balanced +0.070 [−0.040, +0.170], AUC −0.000.

**Held-out synthetic bugs** (707 pairs, length-balanced): `qwen-ctrl-s42` 0.791,
`qwen-mut-cur-s42` 0.818, `enc-mut-cur-s42` 0.902, `tfidf-mut` 0.949, `enc-bal-ctrl-s42` 0.594.
- Qwen trained only on real pairs catches most injected bugs (0.791), where the encoder trained
  the same way is near chance (0.594).
- After two PrimeVul epochs, the Qwen curriculum keeps little of its synthetic-bug advantage
  (+0.027 over its control).

**Subsets** (curriculum minus control, length-balanced):

| subset | n | Δ [95% CI] |
|---|---|---|
| all | 2,640 | −0.013 [−0.038, +0.013] |
| projects never trained on | 539 | −0.005 [−0.075, +0.069] |
| CVEs from 2023–24 | 1,084 | −0.021 [−0.063, +0.023] |
| 1-function commits (cleanest labels) | 763 | +0.041 [−0.017, +0.099] |
| int_overflow | 370 | **−0.122 [−0.189, −0.057]** |
| null_deref | 466 | +0.067 [−0.000, +0.133] |
| oob | 1,327 | −0.003 [−0.037, +0.033] |

- The curriculum hurts on integer overflows. The synthetic set's integer-overflow mutators are
  only "remove an overflow check" and "narrow a size variable", so it may have taught a narrow
  idea of the class. It helps borderline on NULL dereferences, which have the most natural
  mutators (removed NULL checks).
- Post hoc, ten subsets: treat these as leads only.

**Qwen vs the encoder** (post hoc, but not cherry-picked: every Qwen and every encoder trained
with the plain PrimeVul recipe). Pooled over two runs each, (`qwen-ctrl-s42`, `qwen-pv`) minus
(`enc-bal-ctrl-s42`, `enc-bal-ctrl-s43`): **+0.031 [+0.009, +0.055]** length-balanced, AUC
+0.006 [−0.007, +0.018].
- This is the comparison that the "second Qwen seed" proposal was meant to make. Qwen's lead
  on buggy-vs-fixed pairs now holds over two runs.
- Against the best encoder (`enc-mut-cur-s42`) the new control is +0.025 [−0.004, +0.053].

**Blend with `tfidf-mut`** (fixed w = 0.5, the [combine.md](combine.md) rule):

| blend | benchmark length-balanced | Δ vs the model alone |
|---|---|---|
| `bl-qwen-pv` (earlier) | 0.624 [0.600, 0.646] | +0.023 [+0.001, +0.045] |
| `bl-qwen-ctrl-s42` | 0.609 [0.587, 0.632] | −0.012 [−0.035, +0.010] |
| `bl-qwen-mut-cur-s42` | 0.619 [0.596, 0.641] | +0.011 [−0.010, +0.033] |

The blend gain seen for `qwen-pv` **does not replicate** on the new control: the
blend lands at about the same level (0.61–0.62) whichever Qwen goes in.

**The two benchmarks agree more now.** With the two new runs, the rank correlation between
PrimeVul test and the benchmark over 28 fine-tuned models is +0.435 [+0.027, +0.754] (it was
+0.294 [−0.163, +0.675] over 26). Both new Qwen runs rank near the top on both.

## What follows

- The synthetic-bug curriculum is now negative on both model sizes. It removes the length
  lean, but doesn't raise the ceiling.
- Qwen on plain PrimeVul is the best recipe so far (0.60–0.62 over two runs) and beats the
  encoder by about +0.03 on the benchmark. That supports Qwen as the shipped model, if it can
  meet the speed budget.
- Next steps are a user decision. GPU quota left this week is about 50 minutes.

Files: `reports/scores/qwen-{ctrl,mut-cur}-s42_{valid,test,mutvalid,secvul}.npy`,
`qwen-mut-s42_{valid,test}.npy` (600-row subsets), `reports/runs/qwen-*-s42/`,
`reports/runs/qwen-mutation-job/` (job summary, logs, every comparison above),
`reports/scores/bl-qwen-*` and `reports/runs/combine/bl-qwen-*`.
