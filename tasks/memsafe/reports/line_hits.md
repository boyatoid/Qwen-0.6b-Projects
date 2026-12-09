# Line hits: does the line-level head point at the lines the fix changed?

**Verdict (pre-registered): yes, the `enc-sig-lines` token head localises.** On PrimeVul test
its Top-5 line hit rate beats the random expectation by **+0.126 [+0.076, +0.177]**, and the
CI excludes 0. It is modest: the head puts a fixed line in its top 5 for 40% of vulnerable
functions, where random order gets 28%.

## What was measured

- **Models.** The token heads trained with the line-level loss in the signal job
  ([`signal.md`](signal.md)): `enc-sig-lines` (line loss only) and `enc-sig-all` (line loss,
  matched negatives and renaming). Both trained on PrimeVul train pairs only.
- **Functions.** The vulnerable side of every PrimeVul valid and test pair:
  - valid: 268 of 269 usable;
  - test: 239 of 240 usable.
  One pair per split was skipped because its fix touches no non-blank line, or every line.
- **No hint about the fix.** The model reads the whole function with sliding windows, never a
  window centred on the diff.
- **Truth lines** come from a line diff of the vulnerable function against its fix:
  - a line that was changed or deleted counts as a bug line;
  - when the fix only inserts code (typically a missing check), the lines next to the
    insertion point count.
  - Test functions average 161 lines, of which 3.6 are bug lines.
- **Line score.** The highest token score among the line's tokens.
- **Metrics:**
  - Top-1 and Top-5 hit rate: whether a bug line is the first, or among the first five,
    lines in the model's order;
  - IFA: how many lines are read before the first bug line;
  - per-function line AUC.
- **Comparisons:**
  - exact random expectation per function;
  - an oracle that ranks the true lines first (it must score Top-1 = 1);
  - gradient × input attribution from the `enc-sig-lines` classifier and from `enc-pv` (no
    line loss).
- **Rule, fixed before scoring** (`PLAN.md`): a head "localises" only if its test Top-5 minus
  random has a pair-bootstrap 95% CI excluding 0. Valid is reported too; nothing was tuned on
  either split.
- Scoring ran on Kaggle in the scoring-only job `memsafe-score-secvul`
  ([`runs/secvul-job/lines-primevul.log`](runs/secvul-job/lines-primevul.log)). Code:
  [`line_hits.py`](../scripts/line_hits.py). Raw numbers: [`line_hits.json`](line_hits.json).

## PrimeVul test (239 functions)

| method | Top-1 | Top-5 | IFA | line AUC | Top-5 − random [95% CI] |
|---|---|---|---|---|---|
| random | 0.075 | 0.276 | 50.0 | 0.500 | — |
| **head: enc-sig-lines** | **0.193** | 0.402 | 40.3 | 0.655 | **+0.126 [+0.076, +0.177]** |
| head: enc-sig-all | 0.172 | **0.410** | **34.1** | **0.661** | +0.134 [+0.084, +0.187] |
| grad × input: enc-sig-lines | 0.050 | 0.247 | 43.9 | 0.551 | −0.029 [−0.072, +0.014] |
| grad × input: enc-pv | 0.080 | 0.331 | 40.3 | 0.595 | +0.055 [+0.006, +0.103] |
| oracle | 1.000 | 1.000 | 0.0 | 1.000 | +0.724 |

- Top-1 is also above random for both heads: +0.118 [+0.075, +0.164] for `enc-sig-lines`.
- **Paired, Top-5:**
  - Both heads beat gradient × input from either classifier: by +0.07 to +0.16, every CI
    excluding 0.
  - The two heads are tied (all minus lines: +0.008 [−0.038, +0.054]).

## PrimeVul valid (268 functions)

| method | Top-1 | Top-5 | IFA | line AUC | Top-5 − random [95% CI] |
|---|---|---|---|---|---|
| random | 0.103 | 0.346 | 26.5 | 0.500 | — |
| head: enc-sig-lines | 0.164 | 0.470 | 18.5 | 0.645 | +0.124 [+0.075, +0.176] |
| head: enc-sig-all | 0.160 | 0.463 | 17.9 | 0.655 | +0.117 [+0.070, +0.168] |
| grad × input: enc-sig-lines | 0.067 | 0.351 | 23.0 | 0.553 | +0.005 [−0.042, +0.052] |
| grad × input: enc-pv | 0.108 | 0.381 | 20.0 | 0.564 | +0.035 [−0.010, +0.083] |

Valid and test agree closely: the gain over random is about +0.12 on both.

## Where it works: changed lines vs pure insertions

Top-5 hit rate by kind of fix (reported, not tested; the subsets are small):

| split | kind of fix | n | random | enc-sig-lines | enc-sig-all |
|---|---|---|---|---|---|
| test | lines changed or deleted | 161 | 0.292 | **0.447** | **0.466** |
| test | insertion only | 78 | 0.244 | 0.308 | 0.295 |
| valid | lines changed or deleted | 193 | 0.376 | **0.539** | **0.529** |
| valid | insertion only | 75 | 0.268 | 0.293 | 0.293 |

- **Almost all the gain is on fixes that change existing lines.** There the head lifts Top-5
  by about 0.16 over random.
- On insertion-only fixes, such as a missing bounds or NULL check, it is near random. The bug
  there is the absence of code, and the lines next to the insertion point carry little signal.
- For a caller this means the head flags suspicious statements, not missing checks.

## Secondary: SecVulEval pairs (2,632 functions)

The same check on the vulnerable side of the independent pair benchmark
([`secvul_bench.md`](secvul_bench.md); [`line_hits_secvul.json`](line_hits_secvul.json)):

| method | Top-1 | Top-5 | IFA | line AUC | Top-5 − random [95% CI] |
|---|---|---|---|---|---|
| random | 0.127 | 0.416 | 20.3 | 0.500 | — |
| head: enc-sig-lines | 0.209 | 0.501 | 16.3 | 0.620 | +0.085 [+0.071, +0.100] |
| head: enc-sig-all | 0.212 | 0.535 | 14.3 | 0.629 | +0.119 [+0.103, +0.134] |
| grad × input: enc-sig-lines | 0.125 | 0.462 | 15.5 | 0.581 | +0.045 [+0.029, +0.061] |
| grad × input: enc-pv | 0.153 | 0.475 | 14.9 | 0.599 | +0.059 [+0.043, +0.076] |

- **The result holds on independent code** (no CVE, commit or function shared with any of
  PrimeVul), with a slightly smaller gain (+0.085 against +0.126).
- On this larger set `enc-sig-all` beats `enc-sig-lines` (+0.033 [+0.019, +0.048]), a
  difference PrimeVul test was too small to see.
- Both heads still beat gradient × input.

## What this means

- **`hint_lines` can be filled from a trained token head.** It does better than attribution
  from the classifier, which is close to random.
- It is a weak pointer: about 1 in 5 Top-1 hits, against about 1 in 13 for random order.
  The caller should read it as "start reading here", not as the bug's location.
- The head came from a run that was not a better classifier ([`signal.md`](signal.md)). Line
  hints and the function score can come from one model at no extra inference cost: the head is
  one linear layer on hidden states the classifier already computes.
- **Possible next step (GPU, not launched):** retrain with the line loss on more fix diffs
  (such as SecVulEval's non-benchmark rows, or MegaVul), and add a label for "check missing
  after this line" so insertion-only fixes have a target.
