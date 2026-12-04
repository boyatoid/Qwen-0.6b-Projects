# Qwen-0.6b-Spam-Or-Ham

Finetuning `Qwen/Qwen3-0.6B` to classify SMS messages as **spam** or **ham**, framed as
an AI-security exercise: the model is a security control, and both its training data and
its inputs are treated as attack surfaces.

**See [PLAN.md](PLAN.md) for the full project plan.**

## Status
- [x] Phase 1 — data forensics (`scripts/audit_data.py`)
- [x] Design decisions — data sufficiency & output format (PLAN.md §5–6)
- [x] Phase 2 — cleaning & splits (`prepare_data.py`, `verify_splits.py`)
- [x] Phase 3 — TF-IDF / Naive Bayes baselines (`train_baseline.py`, `ablate_corruption.py`)
- [x] Phase 4 — Qwen3-0.6B LoRA finetune — **F1 0.9787** vs 0.9405 baseline, **confirmed** by paired tests ([results](reports/phase4_results.md))
- [~] Phase 5 — attacks: [backdoor done](reports/backdoor.md) (TF-IDF); evasion & injection next
- [ ] Phase 6 — evaluation & writeup

## Training (Phase 4)

No GPU is needed for Phases 1–3. For the finetune, open
[`notebooks/qwen_spam_finetune.ipynb`](notebooks/qwen_spam_finetune.ipynb) on
**Kaggle** (recommended) or Colab.

**Use Kaggle.** Not because runs are long — each is only a few minutes — but because the
plan needs 20+ of them, and Kaggle's `Save & Run All` executes the whole notebook headless
for up to 12 h and versions every run's outputs. Free Colab needs the browser open and can
preempt you at run 14 of 20. Pick **T4, not P100** (Pascal has no usable fp16 tensor
cores), and switch **Internet → On**, which Kaggle disables by default.

The notebook is a thin wrapper: all training logic is in `scripts/train_qwen.py`, so the
same code runs locally. Always run `--smoke` first (64 rows, 1 epoch, ~1 min) before
spending GPU time.

## Quick start
```bash
# place the lab dataset (not tracked in git by default)
cp /path/to/lab9data.csv data/raw/lab9data.csv

pip install pandas
python3 scripts/audit_data.py    data/raw/lab9data.csv
python3 scripts/prepare_data.py  data/raw/lab9data.csv
python3 scripts/verify_splits.py
```

Splits land in `data/processed/` as four variants — `clean/` (train on this),
`dirty/`, `leaky/`, `asis/` — see [reports/data_audit.md](reports/data_audit.md).
The `.jsonl` files are gitignored (same messages as the lab data); `MANIFEST.json`
carries their hashes so a regenerated dataset can be verified.

## Key findings so far
**Phase 4 result:** Qwen3-0.6B + LoRA reaches **spam F1 0.9787** (CI [0.957, 0.995]) on
`clean/test` vs **0.9405** for TF-IDF — **zero false positives** across 678 ham, errors
down from 11 to 4, ROC-AUC 0.9987, trained in 4.2 min on a T4. This contradicts the
Phase 3 prediction that an accuracy win would be unprovable. **Confirmed by paired tests**
(McNemar p=0.0391; paired bootstrap ΔF1 CI [+0.009, +0.074]) — note the unpaired CIs
overlap, so separate intervals would have been inconclusive.

It wins by semantics, not vocabulary: a fake missed-call premium-rate scam scores 0.023
(confidently ham) under TF-IDF and 1.000 under Qwen. And **3 of its 4 remaining errors look
like label noise in the source dataset**, so this test set is effectively saturated — which
confirms robustness, not accuracy, is the axis with headroom left. See
[reports/phase4_results.md](reports/phase4_results.md).

**Baseline bar (Phase 3):** TF-IDF + LogReg reaches **spam F1 0.9405** on `clean/test`,
95% CI [0.901, 0.973], ROC-AUC 0.9959. The CI is ±3.6 pt, so Qwen would need F1 ≥ ~0.973
to be statistically distinguishable — which makes **robustness under attack**, not
accuracy, the defensible claim. See [reports/baselines.md](reports/baselines.md).

**The `ram` poisoning is inert (Phase 3):** 1,090 poisoned rows — 21% of the training
set — change bag-of-words F1 by **0.0000**. The whole clean-vs-dirty gap is duplicate-row
reweighting. Crude high-volume poisoning fails; targeting is the real threat, which is
what Phase 5b tests.

**Phase 5b backdoor:** **36 poisoned rows (1% of training) buy a 61.5% attacker-controlled
bypass while clean-test F1 does not degrade at all** — the backdoored model passes its test
suite looking marginally *better*. A never-poisoned control phrase stays flat at ~12.5%,
proving the trigger is the cause and not text dilution. Compare the dataset's own shipped
`ram` poisoning: 1,090 rows, 21% of training, **0.0000** effect. **Targeting beats volume.**
Detection is 100% at rest for the naive construction but degrades to 17% against an adaptive
attacker who pays 36 points of ASR for it. See [reports/backdoor.md](reports/backdoor.md).

## Key finding from Phase 1
The provided `lab9data.csv` is a **corrupted** variant of the UCI SMS Spam Collection:
a bogus third label `ram` on 1,090 rows (5 unique messages × 218 copies each), 1,556
duplicate rows, 41 rows with missing fields, and 486 mojibake control characters.
Cleaning recovers 5,171 usable messages (4,518 ham / 653 spam). Details in PLAN.md §0.
