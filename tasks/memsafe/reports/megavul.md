# More training pairs: PrimeVul + MegaVul (UniXcoder, 2 seeds)

Kaggle job `memsafe-encoder-megavul` (code `c343eeb`), data from the Kaggle dataset
`boyatoid/memsafe-combined-jmps`. Every file was checked against the committed manifests in
the job's first cell. All 4 runs ended `rc=0`. Weights, scores and logs are kept in the
private Hugging Face repo `boyatoid/memsafe-runs` under `jobs/encoder-megavul/`.

The decision rule and secondary analyses were written into PLAN.md before the launch.

## Runs

All runs use UniXcoder, 3 epochs, `--select balanced`, random negatives and the enc-pv
settings. Only the training pairs change.

| run | training pairs | seeds | train min / run |
|---|---|---|---|
| `enc-half` | half of PrimeVul train (about 940) | 42, 43 | about 15 |
| `enc-bal-ctrl` (existing control, from the mixed job) | all of PrimeVul train (1,881) | 42, 43 | about 30 |
| `enc-mv` | PrimeVul + MegaVul (5,256) | 42, 43 | about 60 |

MegaVul pairs (3,375, from `scripts/build_megavul_train.py`, `reports/megavul_train.json`):
- memsafe classes only;
- CVEs up to 2022;
- no CVE, commit, function text or (project, function name) shared with PrimeVul valid/test
  or the benchmark.

## Primary result: more data does not help

The primary endpoint is length-balanced pair accuracy on the SecVulEval benchmark (2,640
pairs), pooled over seeds as mean_s(enc-mv_s − enc-bal-ctrl_s) on shared resamples.

| | Δ balanced | 95% CI |
|---|---|---|
| **pooled** | **+0.001** | **[−0.019, +0.023]** |
| seed 42 | −0.007 | [−0.034, +0.020] |
| seed 43 | +0.010 | [−0.016, +0.036] |

The rule needs the pooled CI to exclude 0 and both seeds to gain. Neither holds, so **more
data does not help**. The local re-run of the pooled test reproduces the Kaggle JSON exactly.

Other metrics on the benchmark, pooled: AUC over its 5,280 functions +0.010 [+0.001, +0.020]
(B better, but small); raw pair accuracy −0.004 [−0.020, +0.012].

## Secondary results (reported, no decision)

**Benchmark subsets**, pooled Δ balanced, enc-mv minus control (`reports/secvul_subsets.json`):

| subset | n pairs | Δ balanced |
|---|---|---|
| CVEs 2023–2024 (later than all MegaVul training data) | 1,084 | −0.020 [−0.052, +0.012] |
| projects not in PrimeVul train | 539 | −0.026 [−0.094, +0.038] |
| projects in PrimeVul train | 2,101 | +0.008 [−0.013, +0.030] |

**PrimeVul test**, pooled enc-mv minus control:
- balanced pair accuracy: +0.023 [−0.059, +0.098];
- AUC: −0.024 [−0.040, −0.009], so the control ranks better;
- AP: +0.004 [−0.004, +0.012].

**PrimeVul test vs TF-IDF (bar 2):** still fails. Per seed:
- AUC −0.043 and −0.073;
- AP −0.061 and −0.072;
- every CI excludes 0 in TF-IDF's favour.

**Bar 1 on PrimeVul test** (balanced CI lower bound > 0.5):
- enc-mv-s43 passes, at 0.630 [0.531, 0.723];
- enc-mv-s42 does not, at 0.547 [0.446, 0.646].

Both enc-mv runs pass bar 1 on the benchmark.

**Learning curve.** Benchmark balanced pair accuracy:

| training pairs | seed 42 | seed 43 | mean |
|---|---|---|---|
| about 940 (half) | 0.582 | 0.527 | 0.554 |
| 1,881 (PrimeVul) | 0.581 | 0.578 | 0.579 |
| 5,256 (+ MegaVul) | 0.574 | 0.588 | 0.581 |

Pooled half minus control: −0.025 [−0.045, −0.005]. The curve rises up to the full PrimeVul
set, then goes flat when MegaVul's 3,375 pairs are added.

## Post hoc observations (not pre-registered)

- **Half-data runs lean on "longer is buggy".** Their raw pair accuracy on PrimeVul test is
  0.41–0.42, below chance. On the benchmark, enc-half-s42 scores 0.42 on buggy-shorter pairs
  and 0.75 on buggy-longer ones. With fewer pairs, the length cue from the random negatives
  (vulnerable functions are about 4.7× longer than safe ones) wins over the pair loss.
- **MegaVul runs are the most even across the two length groups.** On the benchmark they score
  0.570 / 0.578 (s42) and 0.586 / 0.591 (s43). Extra pairs remove the length lean, but don't
  add any other signal.
- **By bug class** (5 classes, not corrected for multiple comparisons): the only CI that
  excludes 0 is int_overflow, at −0.066 [−0.125, −0.010]. Null-deref leans positive, at +0.037
  [−0.011, +0.086]. Treat both as leads at most.

## Caveats

- **Confound:** an enc-mv epoch has about 2.35× the steps of a control epoch, so "more data"
  also means "more updates". Since nothing improved, this doesn't change the reading.
- **Encoder only:** this tests UniXcoder. Qwen might use extra pairs better, but there is no
  evidence for that, and no Qwen run is planned on this result alone.
- **Labels:** MegaVul marks every function a fix commit changed as vulnerable. PrimeVul's own
  paper found that this rule mislabels many functions, so MegaVul's pairs may be noisier than
  PrimeVul's.

## What follows

The pre-registered branch is **"no help, but half < control"**:

> the curve rises on PrimeVul but MegaVul doesn't add to it: check MegaVul's labels and its
> fit to PrimeVul before using it further.

That check runs on CPU:
- how many MegaVul pairs come from commits that changed several functions;
- how the existing PrimeVul-trained models score MegaVul pairs, against the benchmark;
- a hand check of a sample.

No GPU step is taken before the user agrees.

## Label check (post hoc, CPU; the pre-registered follow-up)

A function changed by a fix commit is not always the buggy one. PrimeVul labels a function only
if it's the single function the commit changed, or the one the NVD entry names. MegaVul labels
every function the commit changed.

| training pairs | pairs | from commits that changed 1 function | ≥ 3 functions | ≥ 10 functions | median changed lines |
|---|---|---|---|---|---|
| PrimeVul train | 1,881 | 89% | 4% | 1% | 6 |
| MegaVul (ours) | 3,375 | 40% | 41% | 10% | 4 |

So about 60% of the MegaVul pairs (about 2,000) come from multi-function commits, where many
of the changed functions are likely collateral edits rather than the bug. Only about 1,350
MegaVul pairs are labelled the way PrimeVul's are. This fits the flat curve: the extra pairs
are mostly noisy, so they add little.

**The benchmark has the same mix:** 29% of its pairs come from 1-function commits and 57%
from commits that changed 3 or more. Models score a little higher on the 1-function pairs:
- enc-bal-ctrl-s42: 0.630 vs 0.567;
- enc-mv-s42: 0.627 vs 0.556.

The other runs show no gap or the reverse (qwen-pv 0.586 vs 0.607), so the evidence is mixed.
If many multi-function pairs are mislabelled, the benchmark has a ceiling well below 1, and
real gains are harder to see on it.

## Files

- `reports/runs/enc-{mv,half}-s4{2,3}/` (metrics, logs)
- `reports/runs/megavul-job/` (job summary and comparisons)
- `reports/runs/megavul/` (pooled PrimeVul-test tests, half-data subsets)
- `reports/runs/secvul/{pooled,enc-*}_{mv,half}*` (benchmark tests)
- `reports/scores/enc-{mv,half}-*`
- `reports/length_balanced_{pairs,secvul}.json` (rows added)
- `reports/secvul_subsets.json` (now with the enc-mv pooled subsets)
