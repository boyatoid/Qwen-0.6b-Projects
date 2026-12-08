# Phase 4: Qwen3-0.6B (primary tier)

> **Correction (Dec 8, after the training-signal job, [`signal.md`](signal.md)):**
> - **Qwen's AUC gain over the encoder is within seed noise.** Re-running enc-pv with only the
>   seed changed moved its test AUC by +0.042, which the paired test also calls significant.
>   Against that reseeded encoder (`enc-sig-ctrl`), qwen-pv differs on nothing: ΔAUC +0.002,
>   ΔAP −0.008, Δpair +0.052, all n.s.
> - **Raw pair accuracy can be inflated by an inverse length rule.** "The shorter side is
>   buggy" scores 0.879. On the length-balanced version (both length rules score 0.5),
>   qwen-pv scores 0.642 [0.543, 0.740] on test and still clears chance; qwen-pv-juliet
>   (0.572 [0.468, 0.681]) does not.

`Qwen/Qwen3-0.6B` as a 6-class function classifier: LoRA r=32 on every attention and MLP
projection, plus the score head. It is trained by `scripts/train_qwen.py`, the same loop the
encoder tier uses ([`encoder.md`](encoder.md)). Sampling, the CE + pair loss, the diff-centred
training windows, best-epoch selection and `metrics.evaluate()` are identical; the tiers differ
only in the model.

**Job:** Kaggle notebook `boyatoid/memsafe-qwen`, built from `notebooks/memsafe_qwen.ipynb`
at commit `3e2c6f3`.
- 2× T4. `qwen-pv` and `qwen-pv-juliet` ran in parallel; the shortcut control ran afterwards
  on GPU0.
- Data came from the `qwen-memsafe-processed` dataset, checked against `MANIFEST.json`.
- The whole job took 9 h 55 min (16:01 → 01:57 UTC).

| setting | value |
|---|---|
| model | `Qwen/Qwen3-0.6B`, 616M parameters; LoRA r=32, α=64, dropout 0.05 + score head: 20.2M trained (3.3%) |
| lr / warmup / weight decay | 2e-4 / 5% / 0.01 |
| window | 2,048 tokens; eval: sliding windows (stride 1,792), max-pooled |
| batch | 16,384 tokens per micro-batch, 32,768 per optimizer step |
| epochs | 2 (so all three runs fit one 12 h session); the best epoch is chosen on validation by mean(AUC, pair accuracy) |
| negatives | 8 safe functions per vulnerable one, freshly sampled each epoch |
| mixed precision | fp16 autocast, gradient checkpointing, mask-free causal attention |

The runs:
- **`qwen-pv`:** PrimeVul train only. This is the headline run.
- **`qwen-pv-juliet`:** plus cleaned Juliet, capped 1:1 against PrimeVul. Comments are
  stripped and the `bad`/`good` identifiers are renamed.
- **`qwen-pv-juliet-shortcut`:** the negative control. It is the same, except Juliet keeps its
  giveaways (`FLAW` comments, `bad`/`good` names).

Files:
- Numbers: `runs/qwen-pv*/metrics.json`.
- The notebook's paired tests: [`runs/qwen-job/`](runs/qwen-job/).
- Scores: `scores/qwen-pv*_{valid,test}.npy`.
- The LoRA adapters (88 MB each) are in the Kaggle job's output, not in git.

Every comparison can be rerun locally. The notebook's tests reproduce exactly:
```bash
R=tasks/memsafe/reports/runs
python3 tasks/memsafe/scripts/compare_models.py --a enc-pv --b qwen-pv \
    --extra-results $R/qwen-pv/metrics.json $R/enc-pv/metrics.json
python3 tasks/memsafe/scripts/repeat_offenders.py --models tfidf length enc-pv qwen-pv qwen-pv-juliet
```

## Results on test

PrimeVul test: 24,502 functions, 310 vulnerable (1.27%), 240 vulnerable/patched pairs. CIs are
95% bootstraps.

| model | AUC | AP | **pair acc** | F1 @ thr | recall @ 5% | AUC, shortest quartile | unseen-project AUC | type macro-F1 |
|---|---|---|---|---|---|---|---|---|
| TF-IDF (the bar) | **0.838** [0.816, 0.859] | **0.131** [0.101, 0.170] | 0.485 [0.421, 0.546] | **0.192** | **0.374** | 0.512 | 0.794 | **0.423** |
| length only | 0.810 [0.787, 0.831] | 0.068 [0.055, 0.091] | 0.121 [0.083, 0.160] | 0.127 | 0.316 | 0.609 | 0.827 | – |
| enc-pv (UniXcoder) | 0.781 [0.755, 0.808] | 0.058 | 0.598 [0.540, 0.656] | 0.120 | 0.287 | 0.642 | 0.778 | 0.238 |
| enc-pv-juliet | 0.798 [0.773, 0.823] | 0.064 | 0.596 [0.540, 0.654] | 0.128 | 0.300 | 0.700 | 0.791 | 0.322 |
| **qwen-pv** | 0.824 [0.803, 0.846] | 0.056 [0.048, 0.068] | **0.642** [0.583, 0.702] | 0.102 | 0.271 | 0.823 | 0.820 | 0.301 |
| **qwen-pv-juliet** | 0.817 [0.794, 0.840] | 0.061 [0.050, 0.078] | **0.627** [0.567, 0.688] | 0.117 | 0.281 | 0.787 | **0.846** | 0.367 |
| qwen-pv-juliet-shortcut (control) | 0.815 [0.792, 0.838] | 0.059 [0.050, 0.072] | 0.656 [0.596, 0.713] | 0.124 | 0.313 | 0.796 | 0.813 | 0.317 |

Two slices are noisy:
- The shortest length quartile holds only **7** of the 310 vulnerable test functions. Read its
  AUC as a direction only.
- Unseen projects have 36 vulnerable functions and 34 pairs.

All three runs kept epoch 2. Per-epoch validation history (selection subset: all 269 valid
pairs, all vulnerable functions, 3,000 random safe ones):

| run | epoch 1 (AUC / pair) | epoch 2 (kept) | test pair acc |
|---|---|---|---|
| qwen-pv | 0.609 / **0.691** | 0.784 / 0.675 | 0.642 |
| qwen-pv-juliet | 0.769 / 0.652 | 0.767 / 0.727 | 0.627 |
| qwen-pv-juliet-shortcut | 0.803 / 0.703 | 0.760 / 0.753 | 0.656 |

**Validation was optimistic every time.** The same set picks the epoch, and test pair accuracy
came in 0.03–0.10 lower.

The old rule (mean of AUC and pair accuracy) traded qwen-pv's best validation pair accuracy
(epoch 1) for AUC. Under the new rule, which selects on pair accuracy (see `encoder.md`), it
would have kept epoch 1. Nothing is re-picked: epoch 1 was never scored on test, and choosing
it now would be choosing with test in view.

### The bar (from `baselines.md`)

| test | qwen-pv | qwen-pv-juliet |
|---|---|---|
| Pair-accuracy CI above 0.5 | **passed**: [0.583, 0.702] | **passed**: [0.567, 0.688] |
| vs TF-IDF, Δpair acc | **+0.156** [+0.077, +0.235] | **+0.142** [+0.056, +0.223] |
| vs TF-IDF, ΔAUC | −0.014 [−0.038, +0.010]: not resolved | −0.021 [−0.048, +0.004]: not resolved |
| vs TF-IDF, ΔAP | −0.075 [−0.111, −0.045]: TF-IDF better | −0.070 [−0.106, −0.039]: TF-IDF better |
| vs TF-IDF, recall @ 5% | 0.271 against 0.374 | 0.281 against 0.374 |
| vs length, ΔAUC | +0.015 [−0.008, +0.038]: not resolved | +0.007 [−0.017, +0.031]: not resolved |
| vs length, Δpair acc | +0.521 [+0.452, +0.590] | +0.506 [+0.431, +0.579] |

**Bar 1 (pair accuracy above chance) is passed. Bar 2 (beat TF-IDF on AUC, AP and recall@5%)
is not.**
- Qwen is the first model in this project that TF-IDF does not significantly beat on AUC: the
  encoders all lost to it, by 0.03–0.06.
- TF-IDF still wins clearly on AP and on recall at a 5% budget.
- On AUC, Qwen only ties function length.

### Qwen vs the encoder (paired)

| B vs A | ΔAUC | ΔAP | Δpair acc |
|---|---|---|---|
| qwen-pv vs enc-pv | **+0.043** [+0.026, +0.062]: Qwen better | −0.001 [−0.018, +0.009] | +0.044 [−0.027, +0.117]: not resolved |
| qwen-pv-juliet vs enc-pv-juliet | **+0.019** [+0.001, +0.038]: Qwen better | −0.002 [−0.021, +0.014] | +0.031 [−0.042, +0.104]: not resolved |

Qwen ranks functions better than the encoder. That gain only brings it level with function
length: length's AUC is 0.810, and neither Qwen run beats it. On the bug-specific signal (pair
accuracy) and on AP, the two tiers are not distinguishable on 240 pairs.

### Does Juliet help Qwen? (qwen-pv-juliet vs qwen-pv, paired)

| metric | Δ (Juliet − no Juliet) | verdict |
|---|---|---|
| AUC | −0.008 [−0.021, +0.005] | not resolved |
| AP | +0.005 [−0.005, +0.018] | not resolved |
| pair acc | −0.015 [−0.079, +0.046] | not resolved |

**No detectable effect on PrimeVul.** Its +0.05 gain in validation pair accuracy at epoch 2 did
not hold on test. For the encoder Juliet gave a small AUC gain (+0.017); for Qwen it gives none.

Juliet does help with naming the bug type:
- Macro-F1 rises from 0.301 to 0.367.
- Integer overflow F1 goes from 0.07 to 0.27, and use-after-free from 0.31 to 0.41.
- The Juliet run is the first model to classify any `double_free` correctly (F1 0.125; there
  are 12 in test).
- Out-of-bounds F1 falls from 0.78 to 0.68, and type accuracy from 0.62 to 0.53.

The type metrics are not paired-tested.

### Shortcut control (qwen-pv-juliet-shortcut vs qwen-pv-juliet, paired)

| | Δ (shortcut − clean) | verdict |
|---|---|---|
| PrimeVul test AUC | −0.002 [−0.016, +0.012] | not resolved |
| PrimeVul test AP | −0.003 [−0.014, +0.007] | not resolved |
| PrimeVul test pair acc | +0.029 [−0.027, +0.085] | not resolved |
| Juliet valid AUC (each run on its own Juliet variant) | 1.000 against 0.990 | – |

**The plan's expectation holds: there is no difference on real code.**
- Juliet's giveaways make Juliet trivial: AUC 1.000 on its own shortcut variant.
- They neither carry over to PrimeVul nor hurt it.
- That differs from the TF-IDF control in `baselines.md`, which carried "comments →
  vulnerable" into real code. With PrimeVul in the mix and the pair loss, Qwen does not.

**Limit of this control:** each run was scored on its own Juliet variant, and cleaned Juliet is
already at 0.990. So "≫ on Juliet" has almost no room to show. The sharper check would score
the shortcut model on *cleaned* Juliet, to see whether it depends on the giveaways. It needs
the saved adapter and about 2 min of GPU time. It has not been run.

### Bug types (test, vulnerable functions only)

| F1 | oob (187) | null_deref (47) | uaf (38) | int_overflow (26) | double_free (12) | macro | type acc |
|---|---|---|---|---|---|---|---|
| enc-pv-juliet | 0.62 | 0.31 | 0.34 | 0.34 | 0 | 0.32 | 0.47 |
| qwen-pv | **0.78** | 0.34 | 0.31 | 0.07 | 0 | 0.30 | **0.62** |
| qwen-pv-juliet | 0.68 | 0.34 | **0.41** | 0.27 | **0.13** | **0.37** | 0.53 |
| qwen-pv-juliet-shortcut | 0.65 | 0.30 | 0.38 | 0.26 | 0 | 0.32 | 0.49 |

## Repeat offenders (post-hoc analysis)

Repeat offenders are defined in [`encoder.md`](encoder.md): test functions whose project and
name are labeled vulnerable in train. There are 330 of them, and 57 are vulnerable.
[`repeat_offenders_test.json`](repeat_offenders_test.json) and
[`repeat_offenders_valid.json`](repeat_offenders_valid.json) now cover all nine models.

| test | AUC | AP | AUC, without repeat offenders | **AP, without repeat offenders** | top-1% hits (of them repeat offenders) |
|---|---|---|---|---|---|
| TF-IDF | 0.838 | 0.131 | 0.809 | **0.054** [0.042, 0.076] | 50 (38) |
| length | 0.810 | 0.068 | 0.789 | 0.045 [0.035, 0.060] | 33 (11) |
| enc-pv-juliet | 0.798 | 0.064 | 0.791 | 0.049 [0.038, 0.067] | 27 (8) |
| qwen-pv | 0.824 | 0.056 | **0.812** | 0.040 [0.033, 0.051] | 21 (9) |
| qwen-pv-juliet | 0.817 | 0.061 | 0.810 | 0.040 [0.033, 0.050] | 22 (14) |
| qwen-pv-juliet-shortcut | 0.815 | 0.059 | 0.798 | 0.041 [0.033, 0.052] | 20 (11) |

**What this table shows:**
- **On AUC, Qwen is the best model once repeat offenders are removed**, though only by a
  little: 0.812 against TF-IDF's 0.809 and length's 0.789. Those differences aren't tested.
- **At the very top of the ranking, Qwen is no better than the encoders.** It puts 20–22
  vulnerable functions in its top 1%, against 18–33 for the encoders, 33 for length and 50
  for TF-IDF. Its AP without repeat offenders (0.040) is within the encoders' range
  (0.039–0.049).
  - Qwen orders the whole population well, but its most confident flags are not more accurate
    than the encoders'.
  - For a caller with a small alert budget, that top of the ranking is what matters.

## Cost

| | qwen-pv | qwen-pv-juliet | qwen-pv-juliet-shortcut |
|---|---|---|---|
| training | 228 min (2 × 114) | 253 min (2 × 127) | 266 min (2 × 133) |
| scoring full valid + test | 49 min | 48 min | 50 min |
| training speed | ~1,430 tok/s, peak 6.4 GiB (T4) | same | same |
| scoring speed | ~6,500–7,000 tok/s (T4) | same | same |
| saved | LoRA adapter, 88 MB (+ the 1.2 GB base) | same | same |

Against UniXcoder on the same T4:
- Qwen is about **12× slower to train** (1,430 against 17,500 tok/s).
- It is about **10× slower to score** (6.7k against 66k tok/s).
- It has 4.9× the parameters.

One Qwen run costs about 4.7 GPU-hours (training plus scoring). One encoder run costs about
35 GPU-minutes. CPU speed, RAM and int8 size are measured in Phase 5a.

## Verdict

1. **Both tiers pass bar 1 and fail bar 2 in the same way.**
   - They tell buggy code from its fix above chance; no baseline can.
   - They don't beat TF-IDF's ranking, and on AUC they only tie function length.
2. **Qwen is not significantly better than the encoder on the bug-specific signal.**
   - On pair accuracy it leads by +0.044 [−0.027, +0.117]. On AP there is no difference.
   - Its significant AUC gain only reaches the level of length.
   - The plan's §0 rule, "ship Qwen unless the smaller model is not significantly worse", reads
     here as **no tier is ready to ship**.
   - Between the two, the encoder is as good on pairs and AP at a tenth of the cost.
   - Qwen still has the better whole-population ranking and the better bug-type naming.
     That's weak evidence, but evidence, that capacity helps somewhere.
3. **Seven runs on four base models sit in the same narrow band on pairs**: 0.56–0.66, with
   overlapping CIs. Base model, size (125M–600M) and Juliet don't move it. **The training
   signal is the bottleneck**, as `encoder.md` concluded.
4. **Juliet does not help Qwen on real code**, though it does help with bug types. Its
   shortcuts don't leak into real code.
5. **Validation is a poor guide at this sample size.** Its pair accuracy was 0.03–0.10
   optimistic on every run.

## Next (proposed; nothing launched)

- **Training-signal experiments on UniXcoder**, at about 35 GPU-minutes each, selecting on validation
  pair accuracy:
  - length- and project-matched negatives, which take away the length shortcut;
  - identifier renaming;
  - a line-level auxiliary loss from the fix diffs.

  Whatever wins is then re-run once on Qwen (about 5 GPU-hours) to check that capacity adds to
  it.
- **Score ensemble** (model + TF-IDF, weights fit on validation only), CPU-only. It would
  combine Qwen's pair signal with TF-IDF's top-of-ranking hits.
- **Shortcut cross-check:** score the shortcut adapter on cleaned Juliet (about 2 min of GPU).
- **GLM distillation (Phase 4c)** if the signal experiments stall. It is the one lever that
  adds new information about *why* code is buggy.
