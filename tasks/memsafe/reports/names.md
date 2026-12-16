# Names vs bugs: training Qwen with renamed variables (Dec 15–16)

**Question (user):** the model seems to learn variable names instead of the bug. Can training
take that away? **Answer: partly, and not by the pre-registered rule.** Training with renamed
variables halved the model's reliance on names, but it did not clearly beat the current model on
renamed code, and it lost too much on original code to pass the guard. It is not adopted.

## Design

- `qwen-rename-s42`: exactly `qwen-ctrl-s42`'s recipe (Qwen3-0.6B + LoRA, PrimeVul, 2 epochs,
  `--select balanced`, seed 42) plus `--rename-ids 0.5`. Half of every epoch's training units
  had their variables renamed to `v0, v1, …` (50.0% and 50.4% in the log), one mapping per
  bug/fix pair so the pair's difference is still only the fix, and a fresh mapping every epoch.
- Kaggle job `memsafe-qwen-rename` (notebook pinned `a257471`), 5 h 2 min on a T4. All steps
  `rc=0`; data manifests matched; the renamed benchmark built in the job matched the one
  `qwen-ctrl-s42` was scored on (sha256 `e8424152…`, asserted).
- Scored on the 2,640-pair benchmark twice: original text, and the renamed copy (seed 0, the same
  file as in `reports/multipass.md`).

## Pre-registered result (PLAN.md, committed `a257471` before launch)

Length-balanced pair accuracy, paired bootstrap over pairs:

| test | `qwen-ctrl-s42` | `qwen-rename-s42` | Δ [95% CI] | rule | verdict |
|---|---|---|---|---|---|
| **primary:** renamed benchmark | 0.552 | 0.579 | +0.027 [−0.001, +0.056] | CI lower > 0 | **fails (narrowly)** |
| **guard:** original benchmark | 0.621 | 0.609 | −0.012 [−0.037, +0.014] | CI lower ≥ −0.02 | **fails** |

Both had to hold. Neither does, so rename training is **not adopted**.

## Reported only

**Reliance on names (original − renamed), length-balanced.** The pre-registration listed each
model's gap as reported-only; the CIs below were computed afterwards (`runs/names/gaps.json`).

| | `qwen-ctrl-s42` gap | `qwen-rename-s42` gap | difference |
|---|---|---|---|
| full benchmark (2,640 pairs) | 0.069 [0.044, 0.096] | 0.031 [0.008, 0.053] | −0.039 [−0.072, −0.008] |
| confirmed pairs (1,159) | 0.075 [0.028, 0.120] | 0.015 [−0.028, 0.055] | −0.060 [−0.118, −0.006] |

On the confirmed pairs: renamed +0.048 [−0.000, +0.097], original −0.012 [−0.055, +0.034]
(absolute: control 0.653 → 0.578 renamed; rename model 0.641 → 0.626).

**PrimeVul test (population ranking, not pairs):**

| | AUC | AP | length-balanced pairs |
|---|---|---|---|
| TF-IDF | 0.838 | 0.131 | – |
| `qwen-ctrl-s42` | 0.824 | 0.062 | 0.712 |
| `qwen-rename-s42` | **0.646** | 0.029 | 0.628 |

Against `qwen-ctrl-s42`: ΔAUC −0.178 [−0.207, −0.151], Δ balanced pairs −0.084 [−0.167, −0.006].

## The caveat that matters: the run kept its first epoch

The fixed selection rule (validation length-balanced pair accuracy) kept **epoch 1** for the rename
run (0.670 vs 0.643 at epoch 2), while the control kept epoch 2. Epoch 1's validation AUC was only
0.618 (epoch 2: 0.742; control: 0.767), and that weak population ranking shows up on PrimeVul test
above. So this result compares a one-epoch rename model with a two-epoch control: the rename
change and the shorter training are mixed together. Only the best epoch's adapter is saved, so
epoch 2 can't be scored after the fact.

## What it means

- **Renaming in training does reduce reliance on names**: the gap between original and renamed
  code roughly halved on the full benchmark (0.069 → 0.031) and nearly vanished on the confirmed
  pairs (0.075 → 0.015). That part of the user's idea works.
- **But it didn't buy accuracy.** The rename model is about as good on renamed code as the control
  is on original code minus the gap it closed; it is not better overall. Some of what the control
  got from names was real signal (`len`, `size`, `buf`).
- **Population ranking got much worse**, most likely because of the epoch-1 checkpoint. For the
  harness, which ranks every function in a file, that matters more than pair accuracy.
- **Layer 2 (name-blind harness) doesn't qualify:** canonicalising names before scoring would give
  0.579 with this model (0.552 with the current one), against the bar of within 0.02 of 0.621.
  The harness keeps scoring the original text.
- One seed throughout.

## Files

- `runs/qwen-rename-s42/` (metrics, training log), `scores/qwen-rename-s42{,-renamed}_secvul.npy`,
  `scores/qwen-rename-s42_{valid,test}.npy`.
- `runs/names/`: comparisons (renamed, original, confirmed pairs, PrimeVul test), length-balanced
  tables, `gaps.json`, and `renamed_thresholds.json` (each model's own valid-tuned threshold,
  used only by McNemar).
- The full job (adapter included) is in the private Hugging Face repo at
  `jobs/memsafe-qwen-rename`.
