# How many benchmark labels are real? (Dec 10)

Pre-registered in PLAN.md ("Label ceiling of the benchmark", commit `ce0bec8`) before any
verdict was read. Script: `scripts/verify_pairs.py`; analysis: `scripts/verified_subsets.py`.

## Method

For each of the 2,640 SecVulEval benchmark pairs, GLM 5.3 (low reasoning, through NanoGPT) saw
the function before the fix, the diff to the fixed version, the CVE and CWE ids, and the commit
message. It answered two questions:

1. Does the before-version of **this function** contain a memory-safety bug that this change
   removes? (yes / no / unclear)
2. Could an expert find that bug from the before-version alone, without the diff?

This is label checking, not detection: GLM sees the fix here, and our models never do.

**Check on GLM, as pre-registered:** I judged the first 40 pairs by hand, blind to GLM's answers
(`reports/runs/verify/hand_secvul_first40.json`). We agree on yes vs not-yes for 36 of 39 pairs
(92%; one pair was too long to send), above the 75% bar. All three disagreements are pairs I
called yes and GLM called no, so GLM is slightly stricter than I am.

Cost: $2.36 billed for 2,570 calls; no errors.

## Result: 44% of the pairs are real in-function memory fixes

| verdict | pairs | share |
|---|---|---|
| yes | 1,159 | 43.9% |
| yes, and findable without the diff | 1,013 | 38.4% |
| no | 1,446 | 54.8% |
| unclear / too long to send | 35 | 1.3% |

- **Fixes that touched one function are mostly real (77% yes, 763 pairs); fixes that touched
  several are mostly not (31% yes, 1,877 pairs).** That fits how the benchmark was built: every
  function a fix commit changed counts as "buggy", and in big commits most of them are
  collateral edits.
- In the hand check, the typical "no" pairs were project-wide renames (`port::error` →
  `tsl::error`), `int` → `size_t` sweeps, signature changes, test code, and functions adapted
  to a fix that lives in another function.
- By class: null dereference 68% yes, use after free 59%, out of bounds 37%, double free 32%,
  integer overflow 25%.
- **Implied ceiling on the full benchmark: about 0.72**, if every not-yes pair is a coin flip
  for any model.

## Scores on the confirmed pairs

Length-balanced pair accuracy with 95% CIs (full table for every model in
`reports/secvul_verified.json`):

| model | all 2,640 pairs | 1,159 confirmed | 1,481 doubtful |
|---|---|---|---|
| `qwen-mut-cur-s42` (synthetic bugs, then PrimeVul) | 0.608 | **0.680** [0.642, 0.717] | 0.559 |
| `ens-all` (every model averaged) | 0.639 | 0.666 [0.626, 0.704] | 0.617 |
| `qwen-ctrl-s42` (plain Qwen) | 0.621 | 0.653 [0.614, 0.691] | 0.605 |
| `enc-mut-cur-s42` (encoder, synthetic then PrimeVul) | 0.596 | 0.646 [0.611, 0.683] | 0.557 |
| `ens-qwen` | 0.628 | 0.640 [0.599, 0.678] | 0.620 |
| GLM 5.3 low, pointwise | 0.558 | 0.630 [0.597, 0.662] | 0.511 |
| TF-IDF on synthetic bugs | 0.588 | 0.628 [0.590, 0.665] | 0.565 |
| `enc-bal-ctrl-s42` (plain encoder) | 0.581 | 0.595 [0.556, 0.633] | 0.565 |
| `qwen-pv` (earlier plain Qwen) | 0.601 | 0.590 [0.548, 0.627] | 0.605 |
| TF-IDF on PrimeVul | 0.510 | 0.532 [0.491, 0.570] | 0.486 |

**What it shows:**

- **Label noise explains part of the gap, not most of it.** On the confirmed pairs the best
  models reach about 0.65–0.68, well short of 1.0. There is real headroom left, so the models
  themselves are still the main limit.
- **The doubtful pairs are not pure coin flips.** Models score 0.55–0.62 on them, so they pick
  up something from refactor-style changes (for example, the "after" side of an `int` →
  `size_t` sweep looks safer). GLM, which judges the code itself, is at chance there (0.511).
- **Post hoc, not planned:** the models trained on synthetic bugs gain most on the confirmed
  pairs and lose most on the doubtful ones. Plain models do the opposite. Paired tests on the
  confirmed pairs, none significant:
  - `qwen-mut-cur-s42` − `qwen-ctrl-s42`: +0.027 [−0.020, +0.074]
  - encoders, two seeds pooled, synthetic curriculum − control: +0.028 [−0.003, +0.061]
  - `ens-all` − `qwen-ctrl-s42`: +0.013 [−0.028, +0.056]
  - `qwen-ctrl-s42` − GLM: +0.023 [−0.026, +0.073]

  So the synthetic-bug curriculum may teach real bug patterns that the noisy full benchmark
  hides. Treat that as a lead to test, not a result.
- Caveat stated in advance: GLM's "yes" may favour obvious bugs, which models also find easier,
  so part of the rise on confirmed pairs is selection. GLM's own pointwise scores (0.630 vs
  0.511) are the most exposed to this.

## What changes

- **`secvul-verified`** (the 1,159 confirmed pairs, written to
  `data/processed/secvul/pairs_verified.jsonl`) is now reported next to the full benchmark,
  never instead of it.
- The same check now runs on the training pairs (PrimeVul and MegaVul), so the next training
  run can use only confirmed pairs.
