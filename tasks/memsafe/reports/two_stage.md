# Two-stage scoring: TF-IDF ranks, a fine-tuned model re-orders the top slice (CPU, post hoc)

**Idea.** Use each model for what it does best:
- TF-IDF ranks the whole population best: AUC 0.838, AP 0.131.
- The matched and mixed models carry more buggy-vs-fixed signal ([`mixed.md`](mixed.md)).

So TF-IDF orders everything, and a stage-2 model re-orders only TF-IDF's top-K slice. Order
outside the slice stays TF-IDF's.

**Pre-registered rule** (fixed before any test score was read;
[`two_stage.py`](../scripts/two_stage.py)):
- For each stage-2 model, K comes from {0.5, 1, 2, 5, 10, 20}% of the split. It is chosen to
  maximise validation AP; ties go to the smaller K.
- The primary pick is the stage-2 model with the highest validation AP.
- **"Helps"** only if ΔAP or Δrecall@5% vs TF-IDF on test has a CI excluding 0 in its favour.

## Validation (picks K)

TF-IDF alone has validation AP 0.1358.

| stage 2 | 0.5% | 1% | 2% | 5% | 10% | 20% |
|---|---|---|---|---|---|---|
| enc-sig-matched (**pick**) | **0.1346** | 0.1253 | 0.1083 | 0.0777 | 0.0596 | 0.0492 |
| qwen-pv | **0.1327** | 0.1239 | 0.1215 | 0.0961 | 0.0788 | 0.0763 |
| enc-mix-s43 | **0.1302** | 0.1219 | 0.1103 | 0.0844 | 0.0666 | 0.0617 |
| enc-mix-s42 | **0.1292** | 0.1200 | 0.1068 | 0.0777 | 0.0600 | 0.0500 |

**Every re-ranking lowers validation AP below TF-IDF alone,** and the loss grows with the slice.
The rule picks the smallest slice (0.5%, about 120 functions) for every model: the least
re-ranking possible.

## Test (paired against TF-IDF, 2,000 bootstrap resamples)

| model | AP | ΔAP vs TF-IDF | recall@1% / 5% | Δ length-balanced pair acc |
|---|---|---|---|---|
| TF-IDF | 0.131 [0.101, 0.170] | | 0.161 / 0.374 | |
| ts-enc-sig-matched (pick) | 0.118 [0.093, 0.152] | −0.013 [−0.033, +0.006] | 0.161 / 0.374 | +0.021 [−0.010, +0.067] |
| ts-qwen-pv | 0.119 [0.094, 0.155] | −0.012 [−0.033, +0.008] | 0.161 / 0.374 | +0.021 [−0.012, +0.070] |
| ts-enc-mix-s43 | 0.118 [0.092, 0.152] | −0.013 [−0.034, +0.005] | 0.161 / 0.374 | +0.023 [−0.010, +0.072] |
| ts-enc-mix-s42 | 0.116 [0.091, 0.152] | −0.016 [−0.035, +0.004] | 0.161 / 0.374 | +0.016 [−0.017, +0.064] |

- **AUC and recall@1%/5% are unchanged by construction.** A 0.5% slice re-orders functions that
  all stay inside the top 1%.
- What changes is the order *within* the top ~120. There, TF-IDF's order beats every model's:
  AP drops by 0.012–0.016 (not significant).
- The McNemar counts in the JSON files (72 vs 11) come from the stage-2 decision threshold
  falling in a different place. They are not a ranking effect.

## Verdict

**Two-stage scoring does not help.** Every point estimate of ΔAP is negative, and validation
already showed that re-ranking TF-IDF's top slice costs AP at every K.

Why (post hoc; see [`encoder.md`](encoder.md) and [`repeat_offenders.py`](../scripts/repeat_offenders.py)):
- 38 of TF-IDF's 50 top-1% hits are repeat offenders: function names that were vulnerable in
  train.
- TF-IDF orders those by name match, which is the strongest signal at the very top.
- The fine-tuned models score repeat offenders lower (AUC on repeat offenders 0.76–0.77 after
  re-ranking, 0.772 for TF-IDF alone), so pushing them down costs hits.

Files:
- `scores/ts-*`;
- `runs/ts-*/metrics.json`;
- paired tests in [`runs/two-stage/`](runs/two-stage/).
