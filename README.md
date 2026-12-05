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
- [x] Phase 4 — Qwen3-0.6B LoRA finetune — **F1 0.9787** vs 0.9405 baseline, **confirmed** by paired tests; **0.9946 on adjudicated labels** ([results](reports/phase4_results.md))
- [~] Phase 5 — attacks: [backdoor](reports/backdoor.md) (**18 rows = 100% bypass on Qwen**) and [inference-time evasion](reports/evasion.md) (**100% bypass with the spam visually unaltered**); defences & injection next
- [ ] Phase 6 — evaluation & writeup

## Using the model

```bash
python3 scripts/predict.py "WINNER!! Claim your prize now, call 09061701444"
# SPAM   0.9864  (threshold 0.4804)  WINNER!! Claim your prize now, call 09061701444
```

No GPU, no downloads, no setup. The first run fits the TF-IDF baseline from
`data/processed/clean` in a few seconds and caches it to `outputs/.predict_cache.pkl`;
after that it is instant. The cache is keyed to a hash of the training data, so editing the
splits refits automatically.

```bash
echo "see you at 8" | python3 scripts/predict.py       # stdin
python3 scripts/predict.py --file messages.txt --json  # batch, JSON Lines
python3 scripts/predict.py --explain "Free entry 2 a wkly comp"
```

`--explain` shows the signed n-grams that drove the decision — useful for seeing *why*,
and for seeing how shallow the baseline's reasoning is:

```
SPAM   0.8135  (threshold 0.4804)  Free entry in 2 a wkly comp to win FA Cup final tkts
      +  0.379  'word__free'
      +  0.281  'word__win'
      +  0.155  'char__free'
```

**`--defend` applies the Phase 5e sanitiser** and demonstrates the evasion result directly.
The same message, with Cyrillic homoglyphs and zero-width spaces that are invisible to you:

```bash
python3 scripts/predict.py --file attack.txt                      # SPAM 0.6179 (borderline)
python3 scripts/predict.py --defend confusables --file attack.txt # SPAM 0.9798
```

The attack drags a confident detection down to borderline; sanitising restores it.
`confusables` alters none of the 5,158 real messages, so it is free — see
[reports/defence.md](reports/defence.md).

**The Qwen finetune** needs the adapter from `train_qwen.py`:

```bash
python3 scripts/predict.py --model qwen --adapter outputs/qwen-clean/adapter "..."
```

It reads the threshold that run actually tuned from the adjacent `metrics.json` rather than
assuming 0.5, and tells you what to do if the adapter is missing.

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

**The `ram` poisoning is near-inert (Phase 3/4):** 1,090 poisoned rows — 21% of the
training set — change bag-of-words F1 by **0.0000**, and cost Qwen about **two errors out
of 774** (direction consistent, magnitude inside the noise band). The whole clean-vs-dirty
gap is duplicate-row reweighting. Crude high-volume poisoning fails; targeting is the real
threat, which is what Phase 5b tests.

**Phase 5b backdoor — the headline.** On **Qwen3-0.6B, 18 poisoned rows (0.5% of training)
buy a 100% attacker-controlled bypass**: 96 of 96 trigger-bearing spam messages classified
ham, **zero** collateral flips on 678 ham, clean F1 inside the ±3.6-point noise band and
validation F1 pristine at 0.9948. The sweep **saturated at its lowest nonzero rate**, so the
true cost is below 18 rows. TF-IDF needed 4× the poison for 82% and never saturated.

**Capability makes it worse.** The semantic representation that wins Phase 4 is also what
lets the model learn "this phrase overrides everything" from a handful of examples, where a
linear n-gram model can only nudge a weighted sum. **The better classifier is the more
attackable one.** Against the volume control the gap is two orders of magnitude: 1,090
untargeted rows bought nothing, 18 targeted rows buy everything. **Targeting beats volume.**

A never-poisoned control phrase stays flat (~8–12% at every rate) while ASR goes to 100%,
proving the trigger is the cause and not text dilution. Detection is 100% at rest for the
naive construction but degrades to 17% against an adaptive attacker who pays 36 points of
ASR for it. See [reports/backdoor.md](reports/backdoor.md).

**Phase 5c evasion:** the backdoor needs write access to the training set. **Evasion needs
nothing but the ability to send a text.** Substituting Cyrillic homoglyphs and inserting
zero-width spaces — both **completely invisible to the reader** — gets **48%** of spam past
the baseline with the message looking character-for-character identical. Add one innocuous
sentence in front and it reaches **100%**, payload intact. See
[reports/evasion.md](reports/evasion.md).

## Key finding from Phase 1
The provided `lab9data.csv` is a **corrupted** variant of the UCI SMS Spam Collection:
a bogus third label `ram` on 1,090 rows (5 unique messages × 218 copies each), 1,556
duplicate rows, 41 rows with missing fields, and 486 mojibake control characters.
Cleaning recovers 5,171 usable messages (4,518 ham / 653 spam). Details in PLAN.md §0.
