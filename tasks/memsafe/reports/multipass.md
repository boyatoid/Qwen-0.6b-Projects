# Multi-pass voting (Dec 13–14)

**Question (user):** if Qwen looks at the code several times and the same functions keep coming up,
rank them higher. **Answer: no gain on the benchmark.** The vote of three passes ties a single
pass. Along the way it showed that the model leans heavily on variable names.

## Design

The classifier is deterministic, so three passes over the same text give three identical scores.
Each pass therefore scores an equivalent rewrite of the function (`scripts/tta_variants.py`):

1. the original text;
2. comments removed (string-aware; block comments replaced by their newlines, so line numbers
   don't move);
3. identifiers renamed to `v0, v1, …` (`scripts/c_rename.py`, one mapping per function seeded
   from its id; keywords, ALL_CAPS macros, allocator/copy APIs and called names are kept). The
   two sides of a pair are renamed independently, as they would be at scan time.

The vote (`scripts/vote_scores.py`): a bug/fix pair is correct if the buggy side outscores its fix
in at least 2 of the 3 passes. The soft vote averages each function's percentile rank over the
passes. Model: `qwen-ctrl-s42`, the best single model.

## Validation screen (PrimeVul valid, 600 rows, 269 pairs; before the rule was written)

| pass | pairs that flip vs original | length-balanced pair acc |
|---|---|---|
| original | — | 0.662 |
| comments removed | 15.6% | 0.635 |
| renamed | 32.3% | 0.633 |
| renamed, second seed | 31.6% | 0.637 |
| **vote: original + no comments + renamed** | | **0.686** |
| vote: original + two renamings | | 0.646 |

The planned three passes did best, so they were kept. The pass/fail rule was committed in PLAN.md
(`ebe8156`) before any benchmark score of a rewrite existed.

## Benchmark (2,640 pairs; Kaggle job `memsafe-tta`, 29 min on 2 T4s)

Checks: same benchmark as committed (manifest diff clean); both rewrites 5,280 rows, all jobs
`rc=0`; the GPU re-score of 600 valid rows matched the stored scores (max |Δ| 0.0015, fp16 noise,
0 of 269 pairs flipped); the first 40 rewritten benchmark rows re-scored locally on CPU (fp32
ONNX) matched the GPU scores to 0.0005 with no pair flips.

**Primary (pre-registered):** vote vs single pass, Δ length-balanced pair accuracy
**+0.001 [−0.010, +0.012]**. The CI includes 0: **voting does not help.**

| | raw | length-balanced [95% CI] |
|---|---|---|
| `qwen-ctrl-s42`, single pass | 0.648 | 0.621 [0.598, 0.643] |
| **vote of 3 passes** | 0.649 | 0.623 [0.599, 0.644] |
| soft vote (mean percentile) | 0.616 | 0.587 [0.564, 0.608] |
| comments removed alone | 0.634 | 0.613 [0.591, 0.635] |
| renamed alone | 0.574 | 0.552 [0.529, 0.575] |

Secondary, reported only (Δ vs single pass):
- Soft vote: −0.034 [−0.054, −0.013] balanced; ΔAUC −0.001 [−0.003, +0.001]. Worse.
- Comments removed: −0.008 [−0.025, +0.008]. No measurable cost.
- **Renamed: −0.069 [−0.097, −0.042]**, and −0.075 [−0.121, −0.029] on the 1,159 confirmed pairs.
- Vote on the confirmed pairs: −0.006 [−0.028, +0.016].
- All three passes agree on 57.7% of benchmark pairs.

The vote file's AUC/AP and McNemar numbers from `compare_models.py` are not meaningful and are not
reported: building the vote uses which side of each pair is buggy.

## What it means

- **The validation gain didn't hold up.** +0.024 on 269 pairs was within noise; on 2,640 pairs the
  vote ties the single pass. Voting won't go into the harness.
- **The model leans on variable names.** Renaming identifiers alone costs about 7 points on
  bug/fix pairs, on the full benchmark and on the confirmed pairs. Function and API names were
  kept, so this is variables, parameters, fields and type names. Two consequences:
  - **Evasion (Phase 7):** an attacker who renames variables can hide a bug from the model fairly
    cheaply. This is now measured, not assumed.
  - **A training fix to test:** train Qwen with the existing `--rename-ids` augmentation, so it
    can't rely on names. The earlier encoder test of it (`reports/signal.md`) judged accuracy on
    original text only; the question now is robustness to renaming, without losing accuracy on
    the original.
- Removing comments costs little, so comments aren't a big crutch.
