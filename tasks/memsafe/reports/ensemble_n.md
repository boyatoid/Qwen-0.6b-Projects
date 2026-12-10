# Ensembles of the trained models (CPU, Dec 10)

Pre-registered in PLAN.md ("Next round", commit `7f1ad17`) before any ensemble score was computed.
Each ensemble is the plain mean of its members' percentile ranks (`combine_scores.py --members`).
Members were fixed by rule, not by benchmark score:

- `ens-qwen`: the 5 Qwen runs trained on real PrimeVul data.
- `ens-enc`: the 19 encoders trained on all of PrimeVul (UniXcoder, ModernBERT, Ettin).
- `ens-all`: half `ens-qwen`, half `ens-enc`.

## Result: no ensemble helps by the pre-registered rule

SecVulEval benchmark (2,640 pairs), length-balanced pair accuracy, paired bootstrap:

| ensemble | score | vs | Δ [95% CI] | verdict |
|---|---|---|---|---|
| `ens-qwen` (5) | 0.628 | `qwen-ctrl-s42` (0.621) | +0.006 [−0.014, +0.029] | not resolved |
| `ens-enc` (19) | 0.604 | `enc-mut-cur-s42` (0.596) | +0.008 [−0.012, +0.028] | not resolved |
| `ens-all` | **0.639** | `qwen-ctrl-s42` (0.621) | +0.018 [−0.006, +0.041] | not resolved |

- `ens-all` has the highest point estimate of anything so far, but the gain is within noise.
- Raw pair accuracy: `ens-enc` +0.020 [+0.003, +0.037] over the best encoder; the others are
  not resolved. AUC is unchanged for all three (within ±0.008).
- The comparator is the best single model, picked on this benchmark, so the test is
  conservative: against a typical member the gains are larger.

PrimeVul test (bar 2, against TF-IDF): AP still loses (`ens-qwen` −0.072, `ens-all` −0.067,
both CIs exclude 0); AUC −0.02, not resolved. Bar 2 still fails.

## What it means

Averaging many models trained the same way adds at most about 0.01–0.02. The models make
mostly the same mistakes, so the limit is in what they learn from (labels, input), not in
run-to-run noise. Mixing the two model families (`ens-all`) gives the largest gain, which fits
the families erring a little differently. This is worth keeping in mind for the later
"several models + ranked choice" harness, but it doesn't raise the ceiling on its own.

Files: `reports/scores/ens-{qwen,enc,all}_*.npy`, `reports/runs/combine/ens-*.json`,
`reports/runs/ensemble-n/`.
