# Data Audit & Preparation — Phases 1–2

Reproduce with:
```bash
python3 scripts/audit_data.py    data/raw/lab9data.csv
python3 scripts/prepare_data.py  data/raw/lab9data.csv
python3 scripts/verify_splits.py
```
Seed `42`. All hashes in `data/processed/MANIFEST.json`.

---

## 1. The source file is corrupted

`lab9data.csv` — 6,738 rows, no header, CRLF, `label,text`. It is a **damaged variant of
the UCI SMS Spam Collection**.

| Defect | Count | Detail |
|---|---|---|
| Bogus third label `ram` | **1,090 rows** | **5 unique messages × exactly 218 copies each.** All 5 also appear as `ham`. |
| Missing label | 4 | text intact |
| Empty text | 37 | label present (33 `ham`, 4 `spam`) |
| Exact duplicate rows | 1,556 | 6,738 rows → 5,172 unique texts |
| C1 control chars | 486 | 475 × `U+0092` where `’` belongs; also `U+0091/93/94/96` |
| Conflicting labels | 5 texts | same text as both `ram` and `ham` |

Labels as shipped: `ham` 4,888 · `ram` 1,090 · `spam` 756 · missing 4.

**The `ram` block is an injection, not a typo.** Five messages, one wrong label, 218
identical copies each is the signature of a crude duplication / label-flip attack.
Cleaning recovers **5,171 messages (4,518 ham / 653 spam, 12.63% spam)** — which matches
the de-duplicated UCI distribution almost exactly, confirming provenance and confirming
the ~1,160 extra rows were added.

### Surface features make the task shortcut-solvable

| Feature | Rows | Share spam |
|---|---|---|
| 5–6 digit shortcode | 213 | **100.0%** |
| Contains URL | 92 | 98.9% |
| Contains `£`/`$` | 236 | 91.9% |
| ALL-CAPS word 4+ | 633 | 60.0% |

A shortcode alone is a **perfect** spam predictor covering a third of all spam at zero
false positives. So the research question is not "can a 0.6B model learn this" but
**"does it learn anything beyond features an attacker can simply delete?"**

### Token lengths (real Qwen3-0.6B tokenizer, cleaned data)

Spam mean 49.6 tok · overall p99 = 75 · p99.9 = 139 · max = 259.
Coverage: `64` → 97.1%, **`96` → 99.7%**, `128` → 99.9%. **Use `max_length=96`.**

---

## 2. Cleaning decisions

1. **Repair C1 mojibake** (`U+0092` → `’`, full cp1252 map), collapse whitespace.
2. **Drop 41 malformed rows** — 4 missing-label, 37 empty-text.
3. **De-duplicate on a case-insensitive normalised key**, then split. Order is the point:
   splitting first puts duplicates on both sides. The key is case-insensitive on purpose
   (`Ok...` / `OK...` are one message for leakage purposes), which collapses 13 more texts
   than the case-sensitive audit count — 5,158 rather than 5,171.
4. **Stratified 70/15/15.**

Two deliberate, load-bearing choices:

- **The 5 `ram`-affected messages are forced into `train`.** The poisoning experiments need
  the poisoned rows in training, and holding 5 of 5,158 messages out of eval costs nothing
  statistically while removing a leakage confound from the clean-vs-dirty comparison.
- **NFKC is deliberately NOT applied.** It would fold the homoglyphs Phase 5c attacks with.
  Unicode normalisation belongs in Phase 5e as a *tested mitigation*, not as an untested
  default baked into the data.

---

## 3. The four dataset variants

| Variant | Train | Val | Test | Differs from `clean/` by | Purpose |
|---|---|---|---|---|---|
| `clean/` | 3,612 | 772 | 774 | — | train the real model |
| `dirty/` | 5,034 | 772 | 774 | training data as-shipped only | cost of poisoned training data |
| `leaky/` | 3,924 | 841 | 842 | split-before-dedup only | cost of the dedup mistake |
| `asis/` | 4,687 | 1,004 | 1,006 | nothing cleaned at all | cost of doing nothing |

```
clean/train  ham 3163  spam 449            (12.43% spam)
clean/val    ham  676  spam  96            (12.44%)
clean/test   ham  678  spam  96            (12.40%)
dirty/train  ham 3410  spam 534  ram 1090  (10.61%) + 1,422 dup rows, 244 mojibake rows
```

**`dirty/` shares byte-identical val and test with `clean/`** (verified by hash). Only the
training data varies, so clean-vs-dirty is a controlled experiment rather than a
confounded one.

### Leakage, correctly attributed

| Variant | Test rows also in train | |
|---|---|---|
| `clean/`, `dirty/` | **0** | 0.0% |
| `leaky/` | 100 / 842 | **11.9%** |
| `asis/` | 266 / 1,006 | 26.4% — **but 164 are `ram` rows** |

This split matters. A single "naive" variant getting all three things wrong at once would
have reported 26.4% as the price of forgetting to de-duplicate. Most of it is actually the
`ram` injection. **The honest cost of the dedup mistake alone is 11.9%** — still large
enough to inflate a reported score meaningfully, but not 26%.

`leaky/` and `asis/` are **negative controls**: `verify_splits.py` asserts they *do* leak,
because zero leakage there would mean the generator is broken.

---

## 4. Statistical power of the frozen test set

`clean/test` = 96 spam / 678 ham. Measured 95% Wilson CIs on spam recall:

| True recall | 95% CI | Width |
|---|---|---|
| 90% | [0.822, 0.944] | ±6.1pt |
| 95% | [0.886, 0.978] | ±4.6pt |
| 98% | [0.929, 0.994] | ±3.3pt |

Reaching ±2pt would need ~480 test spam — 5× what exists.

**A fixed-FPR operating point of 0.5% is not measurable here.** One false positive among
678 ham *is* 0.147% FPR, so the 0.5% target is 3.4 messages; observing zero FPs still
leaves a 95% CI of [0%, 0.563%] — wider than the target. Use ≤2% FPR (≈13.6 messages) if a
fixed-FPR point is wanted, and always report the interval.

**Consequences:** bootstrap CIs on every reported number, 5-fold CV for all ablations, and
**paired** probe sets for the attack experiments (same message with and without the
perturbation), which is both cheaper and far more powerful than an independent synthetic
corpus.

---

## 5. Status

- [x] Phase 1 — forensics (`scripts/audit_data.py`)
- [x] Phase 2 — cleaning, 4 variants, frozen + hashed (`prepare_data.py`, `verify_splits.py`)
- [ ] Phase 3 — TF-IDF / Naive Bayes baselines
