# Score ensemble: fine-tuned model + TF-IDF (CPU only)

**Question.** TF-IDF ranks best at the top: AP 0.131 against ~0.06 for every fine-tuned
model. The fine-tuned models win on buggy-vs-fixed pairs, where TF-IDF is at chance. Can a
combination keep both?

**Method.** [`scripts/ensemble.py`](../scripts/ensemble.py):
- Combine scores as `s = w·pct(model) + (1 − w)·pct(TF-IDF)`, where pct is the percentile
  rank within the split.
- **Pre-registered rule:**
  - w ∈ {0, 0.05, …, 1} maximises **validation AP**.
  - The pick is the model whose ensemble has the highest validation AP.
  - Test scores are read once, after w is fixed.
- Candidates: qwen-pv, qwen-pv-juliet, enc-pv, enc-pv-juliet.
- Each ensemble goes through `metrics.evaluate()` like every other model.
- Files: `runs/ens-*/metrics.json` (with the full validation grid), `scores/ens-*_{valid,test}.npy`,
  and the paired tests in [`runs/ensemble/`](runs/ensemble/).

## Validation: the weight the rule picks

| model | w picked | validation AP: ensemble | model alone | TF-IDF alone |
|---|---|---|---|---|
| qwen-pv | 0.05 | 0.1407 | 0.0572 | 0.1358 |
| **qwen-pv-juliet** (pick) | 0.05 | **0.1408** | 0.0617 | 0.1358 |
| enc-pv | 0.00 | 0.1358 | 0.0522 | 0.1358 |
| enc-pv-juliet | 0.00 | 0.1358 | 0.0543 | 0.1358 |

- Validation AP is best with almost all the weight on TF-IDF.
- Any model weight above 0.05–0.10 lowers it. For qwen-pv, AP is 0.136 at w = 0.10, 0.120 at
  0.30 and 0.107 at 0.50.
- For the encoders the rule picks w = 0, so their "ensembles" are TF-IDF itself.

## Test

| model | AUC | AP | pair acc | recall @ 5% | recall @ 10% | AP, without repeat offenders | top-1% hits (repeat offenders) |
|---|---|---|---|---|---|---|---|
| TF-IDF | 0.838 | 0.131 | 0.485 [0.421, 0.546] | 0.374 | 0.548 | 0.054 [0.042, 0.076] | 50 (38) |
| qwen-pv-juliet | 0.817 | 0.061 | **0.627** [0.567, 0.688] | 0.281 | 0.503 | 0.040 | 22 (14) |
| **ens-qwen-pv-juliet** (pick) | **0.843** | **0.132** | 0.500 [0.433, 0.563] | **0.403** | 0.555 | 0.060 [0.046, 0.082] | 53 (33) |
| ens-qwen-pv | 0.843 | 0.132 | 0.538 [0.475, 0.600] | 0.406 | 0.565 | 0.058 [0.046, 0.078] | 53 (37) |

Paired tests (B − A, 95% CI):

| B vs A | ΔAUC | ΔAP | Δpair acc | Δrecall @ 5%¹ |
|---|---|---|---|---|
| ens-qwen-pv-juliet vs TF-IDF | **+0.005** [+0.004, +0.006] | +0.000 [−0.016, +0.016] | +0.015 [−0.031, +0.060] | **+0.029** [+0.007, +0.045] |
| ens-qwen-pv vs TF-IDF | **+0.005** [+0.004, +0.006] | +0.001 [−0.017, +0.019] | **+0.052** [+0.013, +0.096] | **+0.032** [+0.013, +0.052] |
| ens-qwen-pv-juliet vs qwen-pv-juliet | +0.026 [+0.002, +0.051] | **+0.070** [+0.042, +0.104] | **−0.127** [−0.202, −0.058] | – |

¹ `compare_models.py` has no recall@5% test, so this is a separate paired bootstrap (2,000
resamples, stratified by label, seed 42). It was added after seeing the test numbers.

## Findings

- **The pre-registered ensemble is essentially TF-IDF with a nudge.**
  - It is a small but real step up from TF-IDF: AUC +0.005, and about 9 more vulnerable
    functions in the top 5% (recall 0.40 against 0.37).
  - AP doesn't change.
  - Pair accuracy falls back to chance (0.50), so it loses what the model was good at.
- **Bar 2 is still not passed.** The ensemble beats TF-IDF on AUC and recall@5% but only ties
  it on AP. It also *contains* TF-IDF, so beating TF-IDF here says little about the model.
- **Why AP picks TF-IDF.**
  - Most of TF-IDF's validation AP comes from repeat offenders: 52 of its 61 top-1% hits
    ([`encoder.md`](encoder.md)).
  - An AP objective rewards keeping those names at the top, and any real model weight pushes
    them down.
  - The ensemble's AP without repeat offenders (0.058–0.060) is within TF-IDF's CI.
- **What would make an ensemble worth having** is an objective that values the pair signal.
  One option is validation AP *without* repeat offenders. Another is a fixed pair-accuracy
  floor. Either would be a new pre-registration, chosen after seeing these test numbers, so it
  is labelled as such if run.
  - The training-signal experiments (`memsafe-encoder-signal`) come first. A model with a
    stronger signal would make any ensemble stronger too.
