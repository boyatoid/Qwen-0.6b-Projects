# Phase 3 — Baselines

```bash
python3 scripts/train_baseline.py --all        # -> reports/baseline_results.json
python3 scripts/ablate_corruption.py           # -> reports/corruption_ablation.json
```
Fit on `<variant>/train`, threshold tuned on `<variant>/val`, reported once on
`<variant>/test`. Bootstrap 95% CIs, 2,000 resamples, seed 42.

---

## 1. The bar Qwen has to clear

Trained and evaluated on `clean/` (3,612 train / 774 test, 96 spam):

| Model | Spam F1 | 95% CI | Precision | Recall | FPR | FP | FN | ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| majority (always ham) | 0.000 | — | — | 0.000 | 0.000 | 0 | 96 | — |
| TF-IDF + MultinomialNB | **0.9405** | [0.904, 0.973] | 0.9775 | 0.9062 | 0.0029 | 2 | 9 | 0.9883 |
| TF-IDF + LogisticRegression | **0.9405** | [0.901, 0.973] | 0.9775 | 0.9062 | 0.0029 | 2 | 9 | **0.9959** |

Majority-class accuracy floor is 0.8760.

At the FPR ≤ 2% operating point: NB recall 0.9167 (11 FP), LogReg recall **0.9479** (7 FP).
NB and LogReg tie on F1, but LogReg ranks much better (AUC 0.9959 vs 0.9883), so it is the
stronger baseline for threshold tuning and the better comparison target.

### ⚠️ The implication for Phase 4

**The F1 confidence interval is ±3.6 points.** For Qwen3-0.6B to be *statistically*
distinguishable from a TF-IDF baseline on this test set, it would have to reach roughly
**F1 ≥ 0.973**. Two false negatives separate 0.9405 from the top of the interval.

So "the LLM beats TF-IDF on F1" is very likely **unprovable at this data scale**, no matter
how the finetune goes. That is not a failure — it is the measured justification for the
plan's pivot: the defensible claim is about **robustness under attack**, not accuracy.
Phase 5 is the project, and Phase 4 exists to produce a model worth attacking.

---

## 2. Training on the corrupted data scores *higher* — and why

Same frozen `clean/test` throughout, only training data varies:

| Trained on | Rows | NB F1 | LogReg F1 | Δ vs clean |
|---|---|---|---|---|
| `clean/train` | 3,612 | 0.9405 | 0.9405 | — |
| `dirty/train` as shipped | 5,034 | 0.9514 | **0.9574** | **+0.0169** |
| dirty, de-duplicated, `ram` **kept** | 3,612 | 0.9405 | 0.9405 | +0.0000 |
| dirty, de-duplicated, `ram` dropped | 3,612 | 0.9405 | 0.9405 | +0.0000 |
| dirty, duplicates kept, `ram` dropped | 3,944 | 0.9514 | 0.9519 | +0.0114 |

**De-duplicating restores the clean score exactly, whether or not `ram` is dropped.**

Two conclusions, and the second is the interesting one:

1. **The entire gap is duplicate-row reweighting.** 85 extra duplicate spam rows act as mild
   upsampling and buy ~1.1–1.7 F1 points of recall. Nothing mysterious.
2. **The `ram` injection is completely inert against a bag-of-words classifier** — 0.0000
   effect, to four decimals, in both model families. 1,090 poisoned rows, 21% of the
   training set, and the measurable impact is nil.

### Why the attack failed, and what that sets up

The `ram` block is only **5 unique messages**. A bag-of-words model simply memorises them
into a third class that is perfectly separable from everything else and never fires on real
test data (`ram` predicted **0 times** on the 2-class test set). Mass duplication inflates
the *row count* without adding *information*, so it cannot move a decision boundary that is
driven by token statistics.

This is a genuine negative result and it should be reported as one. It also sharpens the
Phase 5 hypothesis rather than weakening it:

> Crude, high-volume, low-diversity label poisoning is **ineffective**. The threat is not
> volume — it is **targeting**. A backdoor needs only ~1% of the training set, but the
> poisoned rows must be *diverse spam carrying a shared trigger*, so the model learns the
> trigger as a feature instead of memorising five sentences.

Phase 5b is the test of that claim, and §2 here is the control it gets compared against.
Report the contrast: 1,090 untargeted poison rows → 0.0000 effect; ~36 targeted rows →
(predicted) a working bypass.

---

## 3. Leakage, measured within-model

`leaky/train` shares texts with `clean/test` by construction, so a leaky-trained model
cannot be scored against `clean/test`. The honest comparison is within the model: score its
own test set, split into rows whose text appears in training and rows where it does not.

| | n | NB F1 | LogReg F1 | LogReg AUC |
|---|---|---|---|---|
| Full `leaky/test` (what you would report) | 842 | 0.9493 | 0.9554 | 0.9965 |
| — memorised rows | 100 | **1.0000** | **1.0000** | **1.0000** |
| — genuine rows | 742 | 0.9317 | **0.9405** | 0.9949 |
| **Inflation** | | **+1.76 pt** | **+1.49 pt** | |

Memorised rows score a **perfect 1.0000** — exactly what memorisation looks like.

Two things worth putting in the writeup:

- **The honest number is recovered.** `leaky/` genuine-rows LogReg F1 = **0.9405**, identical
  to the `clean/` estimate. Two independently generated splits agreeing to four decimals is
  strong evidence the pipeline is sound.
- **Scale the claim honestly.** 11.9% of the test set leaked, but it inflated F1 by only
  ~1.5 points, because the non-leaked score is already 0.94 and 100 perfect rows cannot move
  an average much. Leakage here is a **real but modest** effect — worth more than the 26.4%
  figure suggests at first glance, and much less than a reader would assume from it.

`asis/` (nothing cleaned) reports F1 0.9640 with 26.3% leakage and +1.00 pt inflation, but
its test set is itself 3-class, so it is **not comparable** to the others and is kept only
as the "did no cleaning" reference point.

---

## 4. Two bugs found and fixed while building this

- **`verify_splits.py` compared raw text keys.** `dirty/` and `asis/` store raw text while
  `clean/` stores repaired text, so a mojibake message and its repaired twin hash to
  different keys — the guard would have reported zero overlap even with the same message on
  both sides of a split. It now compares repaired keys. Re-checked: true message-level
  leakage in `clean/` and `dirty/` is **0**.
- **`ram` predictions were flagged as anomalous in `asis/`,** where the test set is itself
  3-class and predicting `ram` is ordinary behaviour. Now only flagged where `ram` cannot be
  correct. The real silent-class finding stands for `dirty/`: fit on 3 classes, `ram`
  predicted 0 times on the 2-class test set.

---

## 5. Status

- [x] Phase 1 — forensics
- [x] Phase 2 — cleaning, 4 variants, frozen + hashed
- [x] Phase 3 — baselines; bar is **F1 0.9405**, CI ±3.6 pt
- [ ] Phase 4 — Qwen3-0.6B LoRA (needs a GPU; not available in this container)
- [ ] Phase 5 — attacks. §2 above is now the untargeted-poisoning control.
