# Phase 4 — Qwen3-0.6B LoRA result

**Source:** Kaggle notebook run `boyatoid/qwen-spam-finetune`, reported by the user.
Not reproduced in the dev container (no GPU, and Kaggle refuses API access from a
datacenter IP). Numbers below are as reported by the run; the model artifacts and
`test_scores.npy` have not been pulled into the repo yet.

## Headline

| Model | Spam F1 | 95% CI | Precision | Recall | FP | FN | ROC-AUC | Train |
|---|---|---|---|---|---|---|---|---|
| TF-IDF + LogReg | 0.9405 | [0.901, 0.973] | 0.9775 | 0.9062 | 2 | 9 | 0.9959 | ~0 |
| **Qwen3-0.6B LoRA** | **0.9787** | [0.957, 0.995] | **1.0000** | 0.9583 | **0** | 4 | **0.9987** | 4.2 min |

Same frozen `clean/test`: 774 rows, 96 spam, 678 ham. Δ F1 **+0.0382**.

This **contradicts the Phase 3 prediction** that an accuracy win would be unprovable at
this data scale. It is recorded as a correction, not quietly dropped.

Three things improved together, which is what makes it credible:

- **Zero false positives on 678 ham.** Precision 1.0000. For a spam filter this is the
  number that matters — no legitimate message was destroyed.
- **Errors fell from 11 to 4**, and the recall gain (0.9062 → 0.9583) came *without*
  trading precision, which is the usual way F1 gets inflated.
- **ROC-AUC rose 0.9959 → 0.9987.** The ranking got better, not just the threshold. A
  threshold-tuning artifact would not move AUC.

4.2 minutes on a T4 matches the predicted "a few minutes" for ~340 steps.

## ⚠️ The win is not yet formally established

The notebook's verdict — "CI lower bound clears the baseline point estimate" — is a
**heuristic, not a statistical test**, and it was too confident. Both models scored the
*same* 774 examples, so their errors are correlated and the comparison is **paired**.
Separate confidence intervals are the wrong instrument: here they even overlap
(0.957–0.973), and overlapping CIs neither establish nor refute a paired difference.

The correct test is **McNemar** on the paired decisions. Its outcome depends on how much
the two models' errors overlap, which the aggregate metrics do not reveal:

| Qwen errors also made by baseline | b | c | McNemar p | |
|---|---|---|---|---|
| 0 (worst case) | 4 | 11 | 0.1185 | not significant |
| 1 | 3 | 10 | 0.0923 | not significant |
| 2 | 2 | 9 | 0.0654 | not significant |
| 3 | 1 | 8 | 0.0391 | significant |
| 4 (best case) | 0 | 7 | 0.0156 | significant |

So the result ranges from **p = 0.016 to p = 0.119** depending on data not in the table.
High overlap is likely — both models presumably miss the same subtle spam — but "likely"
is not a result.

**One file settles it:** `outputs/qwen-clean/test_scores.npy`, which `train_qwen.py`
already saves. Then:

```bash
python3 scripts/compare_models.py \
  --a reports/scores/clean/logreg_test_scores.npy --a-name "TF-IDF+LogReg" --a-threshold 0.4804 \
  --b outputs/qwen-clean/test_scores.npy --b-name "Qwen3-0.6B" --b-threshold <from metrics.json> \
  --labels reports/scores/clean/test_labels.npy
```

This runs McNemar plus a paired bootstrap on the F1 difference, and prints the unpaired
view alongside to show the contrast.

## Two honest caveats to carry into the writeup

**"Zero false positives" does not mean FPR = 0.** With 678 ham and 0 observed FP, the 95%
CI on FPR is **[0%, 0.563%]** — one unlucky message would be 0.147%. The claim is "FPR
below ~0.56% at 95% confidence", not zero. This is the same test-set power limit flagged
in `data_audit.md` §4.

**Only 4 false negatives remain**, so every further comparison is being decided by a
handful of examples. Read those 4 messages: with errors this sparse, error analysis is
more informative than another metric.

## Status

- [x] Phase 4 — trained, F1 0.9787, beats baseline by +0.0382
- [ ] Confirm with a paired test (needs `test_scores.npy`)
- [ ] Error analysis on the 4 remaining false negatives
- [ ] Phase 5 — attacks. The Phase 3 finding stands: the shipped `ram` poisoning was
      inert, so targeting, not volume, is the threat to demonstrate.
