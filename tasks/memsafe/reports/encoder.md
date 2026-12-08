# Phase 4: encoder tier (UniXcoder-base, 125M)

> **Correction (Dec 8, [`signal.md`](signal.md)):**
> - **Seed noise.** enc-pv re-run with seed 43 (`enc-sig-ctrl`) scored test AUC 0.823 against
>   0.781. Single-seed AUC differences of up to ~0.04 between fine-tuned models, including the
>   base-model comparison below, are not evidence.
> - **Pair accuracy and length.** "The shorter side is buggy" scores raw pair accuracy 0.879.
>   On the length-balanced version (both length rules score 0.5), enc-pv scores 0.509
>   [0.414, 0.609] on test, so its bar-1 pass does not survive. The reseeded run scores 0.633
>   [0.533, 0.724]. Both are 0.613 on validation. With only 24 buggy-longer test pairs, these
>   numbers can't rank models.

The "how small can it go" comparison for Qwen3-0.6B. `microsoft/unixcoder-base`, full
fine-tune, trained by `scripts/train_encoder.py`. That is `train_qwen.py`'s loop with
`--arch encoder`, so sampling, the CE + pair loss, windowing, best-epoch selection and
`metrics.evaluate()` are the same as Qwen's.

**Run:** Kaggle notebook `boyatoid/memsafe-encoder`, built from
`notebooks/memsafe_encoder.ipynb` at commit `9088bc1`. 2× T4, one run per GPU, data from the
`qwen-memsafe-processed` dataset (checked against `MANIFEST.json`). The whole job took 40 min.

| setting | value |
|---|---|
| model | `microsoft/unixcoder-base`, 125.9M parameters, all trained |
| lr / warmup / weight decay | 2e-5 / 5% / 0.01 |
| window | `<s> <encoder-only> </s>` + 1,020 code tokens + `</s>`; eval: sliding windows (stride 896), max-pooled |
| batch | 8,192 tokens per micro-batch, 32,768 per optimizer step |
| epochs | 3; the best epoch is chosen on validation by mean(AUC, pair accuracy) |
| negatives | 8 safe functions per vulnerable one, freshly sampled each epoch |
| mixed precision | fp16 autocast, fp32 weights, loss scaling |

Numbers: [`runs/enc-pv/metrics.json`](runs/enc-pv/metrics.json),
[`runs/enc-pv-juliet/metrics.json`](runs/enc-pv-juliet/metrics.json), the paired tests in
[`runs/encoder-job/`](runs/encoder-job/), and the scores in `scores/enc-pv*_{valid,test}.npy`.
Every comparison below can be rerun locally:
```bash
python3 tasks/memsafe/scripts/compare_models.py --a tfidf --b enc-pv \
    --extra-results tasks/memsafe/reports/runs/enc-pv/metrics.json
python3 tasks/memsafe/scripts/repeat_offenders.py --models tfidf length enc-pv enc-pv-juliet
```

## Results on test

PrimeVul test: 24,502 functions, 310 vulnerable (1.27%), 240 vulnerable/patched pairs. CIs are
95% bootstraps.

| model | AUC | AP | **pair acc** | F1 @ thr | recall @ 5% | AUC, shortest quartile | unseen-project AUC | type macro-F1 |
|---|---|---|---|---|---|---|---|---|
| TF-IDF (the bar) | **0.838** [0.816, 0.859] | **0.131** [0.101, 0.170] | 0.485 [0.421, 0.546] | **0.192** | **0.374** | 0.512 | 0.794 | **0.423** |
| length only | 0.810 [0.787, 0.831] | 0.068 | 0.121 [0.083, 0.160] | 0.127 | 0.316 | 0.609 | **0.827** | – |
| **enc-pv** | 0.781 [0.755, 0.808] | 0.058 [0.047, 0.077] | **0.598** [0.540, 0.656] | 0.120 | 0.287 | 0.642 | 0.778 | 0.238 |
| **enc-pv-juliet** | 0.798 [0.773, 0.823] | 0.064 [0.052, 0.085] | **0.596** [0.540, 0.654] | 0.128 | 0.300 | **0.700** | 0.791 | 0.322 |

The shortest length quartile holds only **7** of the 310 vulnerable test functions, so its AUC
is very noisy: read it as a direction only. The same goes for unseen-project figures
(36 vulnerable functions, 34 pairs).

Both runs picked epoch 3. Per-epoch validation history (selection subset: all 269 valid pairs,
all vulnerable functions, 3,000 random safe ones):

| run | epoch 1 (AUC / pair) | epoch 2 | epoch 3 (kept) |
|---|---|---|---|
| enc-pv | 0.779 / 0.455 | 0.761 / 0.626 | 0.738 / 0.652 |
| enc-pv-juliet | 0.765 / 0.597 | 0.748 / 0.662 | 0.757 / 0.662 |

Test pair accuracy is about 0.06 below validation's. That's expected, because the same
validation set picks the epoch.

### The bar (from `baselines.md`)

| test | enc-pv | enc-pv-juliet |
|---|---|---|
| Pair-accuracy CI above 0.5 | **passed**: [0.540, 0.656] | **passed**: [0.540, 0.654] |
| vs TF-IDF, Δpair acc | **+0.113** [+0.031, +0.198] | **+0.110** [+0.025, +0.194] |
| vs TF-IDF, ΔAUC | −0.057 [−0.083, −0.031]: TF-IDF better | −0.040 [−0.067, −0.015]: TF-IDF better |
| vs TF-IDF, ΔAP | −0.074 [−0.109, −0.042]: TF-IDF better | −0.067 [−0.102, −0.036]: TF-IDF better |
| vs length, ΔAUC | −0.028 [−0.053, −0.005]: length better | −0.012 [−0.035, +0.010]: not resolved |
| vs length, Δpair acc | +0.477 [+0.402, +0.546] | +0.475 [+0.406, +0.542] |

**Bar 1 (pair accuracy above chance) is passed. Bar 2 (beat TF-IDF on AUC, AP and recall@5%)
is not.** The encoder is the first model in this project that reliably tells a buggy function
from its own fix on unseen code. No baseline could. But it ranks buggy functions among
*all* functions worse than TF-IDF. On AUC, enc-pv is even worse than function length, and
enc-pv-juliet only ties it.

### Does Juliet help? (enc-pv-juliet vs enc-pv, paired)

| metric | Δ (Juliet − no Juliet) | verdict |
|---|---|---|
| AUC | +0.017 [+0.005, +0.028] | Juliet better |
| AP | +0.006 [−0.003, +0.016] | not resolved |
| pair acc | −0.002 [−0.065, +0.056] | not resolved |

Juliet's validation gain on pairs (+0.14 after epoch 1, +0.01 by epoch 3) does not show up on
test. It helps a little with ranking (on short functions too, but that quartile has only 7
vulnerable functions), and with naming the bug type (macro-F1 0.24 → 0.32: null deref 0.04 → 0.31,
integer overflow 0.19 → 0.34). Neither run ever predicts `double_free` correctly (12 test
functions). On cleaned Juliet's own valid split the model scores AUC 0.988, so Juliet is easy.

## Why TF-IDF wins on AP: repeat offenders (post-hoc analysis)

*This analysis was done after seeing the encoder's test results. It fits nothing and changes
no model or bar, so it is safe to run on test, but it is not pre-registered.
[`repeat_offenders.py`](../scripts/repeat_offenders.py),
[`repeat_offenders_test.json`](repeat_offenders_test.json),
[`repeat_offenders_valid.json`](repeat_offenders_valid.json).*

TF-IDF's top 1% of test holds 50 vulnerable functions, and **38 of them are "repeat
offenders"**: a function with the same project and name is labeled vulnerable in train. The
same function had an earlier CVE, which the time split put in train. Repeat offenders are 330
of 24,502 test functions (1.3%), but 17% of them are vulnerable, against 1.05% of the rest.
TF-IDF remembers their names. That says nothing about whether this version of the code is
buggy (TF-IDF is at chance on pairs), and it can't carry over to code that isn't in PrimeVul.

| test | AUC | AP | AUC, without repeat offenders | **AP, without repeat offenders** | top-1% hits (of them repeat offenders) |
|---|---|---|---|---|---|
| TF-IDF | 0.838 | 0.131 | 0.809 | **0.054** [0.042, 0.076] | 50 (38) |
| length | 0.810 | 0.068 | 0.789 | 0.045 [0.035, 0.060] | 33 (11) |
| enc-pv | 0.781 | 0.058 | 0.771 | 0.044 [0.033, 0.062] | 21 (8) |
| enc-pv-juliet | 0.798 | 0.064 | 0.791 | 0.049 [0.038, 0.067] | 27 (8) |

Validation shows the same pattern: TF-IDF's AP falls from 0.136 to 0.064 without repeat
offenders, and 52 of its 61 top-1% hits are repeat offenders.

What this means:
- **Most of TF-IDF's AP lead comes from 57 test functions** whose name was vulnerable in
  train. Without them, all four models have APs within each other's CIs.
- **The neural models barely beat length on unpaired ranking.** Without repeat offenders, length
  scores AUC 0.789 and enc-pv-juliet 0.791. Their real gain is the pair signal, where length
  can't help.
- **From now on, reports add these "without repeat offenders" columns next to the
  pre-registered bar.** The bar itself stays as written in `baselines.md`. A function-history
  prior is also legitimate for the suite: a caller scanning a well-known project could use one.
  But it should be a separate, explicit feature, not something a model gets by memorising names.

## Cost

| | enc-pv | enc-pv-juliet |
|---|---|---|
| training | 28.1 min (3 × 9.2) | 30.9 min (3 × 10.0) |
| scoring valid + test | 7.3 min | 7.2 min |
| training speed | ~17,500 tok/s, peak 5.4 GiB (T4) | same |
| scoring speed | ~66,000 tok/s (T4) | same |
| saved model | 0.5 GB fp32 safetensors | same |

The model is saved in the Kaggle job's output (`outputs/enc-*/model/`), not in git. CPU speed,
RAM and int8 size are measured in Phase 5a.

## Base model comparison: ModernBERT-base and Ettin-150m vs UniXcoder

**Question:** do newer encoders with heavy code pretraining beat UniXcoder?

**Setup:**
- Kaggle job `boyatoid/memsafe-encoder-bases`, built from `notebooks/memsafe_encoder_bases.ipynb`
  at commit `c88dc28`, 65 min.
- Bases: `answerdotai/ModernBERT-base` and `jhu-clsp/ettin-encoder-150m`. Both are 149.6M,
  ModernBERT architecture, 22 layers, and native in transformers.
- Trained exactly like enc-pv (PrimeVul only, 1,024-token windows, 3 epochs, same seed and
  selection rule) except lr 5e-5, which is in ModernBERT's own fine-tuning range.
- The base to carry forward was fixed on validation, before any test number, by the same rule
  that picks epochs: the highest mean of validation AUC and pair accuracy.
- Files: [`runs/bases-job/`](runs/bases-job/), `runs/enc-{mbert,ettin}-pv/`,
  `scores/enc-{mbert,ettin}-pv_*.npy`.

| validation, kept checkpoint | AUC | pair acc | selection score |
|---|---|---|---|
| ModernBERT (epoch 1 of 3) | 0.779 | 0.675 | **0.727**: picked |
| Ettin (epoch 3) | 0.743 | 0.693 | 0.718 |
| UniXcoder (epoch 3) | 0.738 | 0.652 | 0.695 |

| test | AUC | AP | pair acc | recall @ 5% | AP, without repeat offenders | AUC, shortest quartile (7 vulnerable) | type macro-F1 |
|---|---|---|---|---|---|---|---|
| UniXcoder (enc-pv) | 0.781 | 0.058 | **0.598** [0.540, 0.656] | 0.287 | 0.044 | 0.642 | 0.238 |
| ModernBERT (enc-mbert-pv) | **0.810** | 0.056 | 0.562 [0.502, 0.619] | 0.290 | 0.039 | 0.493 | 0.205 |
| Ettin (enc-ettin-pv) | 0.774 | 0.061 | 0.596 [0.537, 0.654] | 0.290 | 0.046 | 0.721 | **0.326** |

Paired tests against UniXcoder (B − A, 95% CI):

| B vs enc-pv | ΔAUC | ΔAP | Δpair acc |
|---|---|---|---|
| ModernBERT | +0.029 [+0.011, +0.049]: ModernBERT better | −0.001 [−0.016, +0.010] | −0.035 [−0.100, +0.031] |
| Ettin | −0.007 [−0.025, +0.011] | +0.004 [−0.012, +0.018] | −0.002 [−0.069, +0.067] |

Against the baselines: ModernBERT ties length on AUC (+0.0004 [−0.015, +0.017]), and its pair
gain over TF-IDF is not resolved (+0.077 [0.000, +0.156]). Ettin beats TF-IDF on pairs
(+0.110 [+0.033, +0.194]) and loses to it on AUC and AP, exactly like UniXcoder.

**Findings**
- **Neither base beats UniXcoder on what matters.** No pair-accuracy difference is
  significant. ModernBERT's AUC gain over UniXcoder is real, but it only matches function
  length: on test it ties length exactly. Nothing changes on AP once repeat offenders are
  removed.
- **The pre-registered pick did worst on pairs.** Validation chose ModernBERT's *epoch 1*:
  its validation pair accuracy fell in epochs 2–3 (0.675 → 0.615 → 0.636) while its training
  pair loss kept falling, so it overfit the 1,881 repeated training pairs at lr 5e-5.
  - Its epoch-1 checkpoint had learned little beyond length: it is at chance on the shortest
    quartile, its pair accuracy barely clears 0.5, and it never predicts `int_overflow` or
    `null_deref`.
  - Its validation pair accuracy (0.675) was optimistic, falling to 0.562 on test.
- **The selection rule rewards the length shortcut.** Half of the mean is AUC, which a
  length-like checkpoint scores well on. That's how an epoch-1 model won both the epoch choice
  and the base choice.
  - **Changed for future runs:** select on validation **pair accuracy**, with validation AUC
    only breaking ties.
  - This result prompted the change, so the new rule applies only to runs from now on.
    Nothing reported here is re-picked with it: that would be choosing on test.
- **Ettin learns like UniXcoder and ends in the same place.** Its validation pair accuracy
  rose every epoch (0.517 → 0.667 → 0.693) and its test numbers match UniXcoder's. It is the best
  encoder at bug types (null deref 0.41, int overflow 0.23).
- **Four very different models land in the same narrow band on pairs**: UniXcoder 0.598,
  Ettin 0.596, ModernBERT 0.562, and Qwen3-0.6B 0.642 ([`qwen.md`](qwen.md)). The base model and its
  size aren't the bottleneck. The training signal is. The next experiments go after it:
  length- and project-matched negatives, identifier renaming, and line-level supervision
  from the fix diffs.
- **Cost.** The ModernBERT-family models are about 1.75× slower to train (10k against
  17.5k tok/s) and about 2× slower to score (32k against 66k tok/s on a T4).
  **UniXcoder stays the encoder of choice.**

## Next
- **Qwen3-0.6B: done**, see [`qwen.md`](qwen.md). Against UniXcoder, Qwen's AUC is +0.043
  (significant), its pair accuracy +0.044 (not resolved) and its AP the same. It also ties
  length on AUC.
- **Score ensemble** (model + TF-IDF, weights fit on validation only). It would combine the
  pair signal with TF-IDF's whole-population ranking. Proposed, not run.
- **Encoder batch size.** The 8k-token batch used only 5.4 of 15 GiB. A rerun could use 16k.
- **Training-signal experiments on UniXcoder** (30 min each): length- and project-matched
  negatives, identifier renaming, a line-level auxiliary loss. They select on validation pair
  accuracy.
